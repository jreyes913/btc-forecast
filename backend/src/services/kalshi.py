"""Read-only Kalshi market data for the hourly BTC price markets (no API key needed).

Kalshi's market-data endpoints are public. This module only ever reads; it cannot see
an account or place orders. It is isolated and fail-safe: every network or parsing
problem becomes a status on the snapshot, never an exception in the app.

Series ``KXBTCD`` lists one event per hourly deadline ("BTC price on Nov 13 at 10pm
EST?"), each with one market per $100 strike: "greater" than ``floor_strike`` (e.g.
66099.99 means "$66,100 or above", the same as the strike table's "chance >= strike").
Kalshi settles these on CF Benchmarks' averaged index, not Coinbase.
"""

from __future__ import annotations

import dataclasses as dc
import datetime as dt
import logging
import threading
import time as tm

import requests as rq

from src.services.ladder import deadline_for
from src.settings import (
    KALSHI_BASE_URL,
    KALSHI_EVENTS_REFRESH_SECONDS,
    KALSHI_POLL_SECONDS,
    KALSHI_SERIES,
)

log = logging.getLogger(__name__)
TIMEOUT_S = 10
# Kalshi rate-limits unauthenticated reads tightly: space requests out, and back off
# (honouring Retry-After) once on HTTP 429.
MIN_REQUEST_SPACING_S = 1.5
RATE_LIMIT_BACKOFF_S = 3.0


@dc.dataclass(frozen=True)
class Quote:
    ticker: str
    yes_bid: float | None  # cents
    yes_ask: float | None
    no_bid: float | None
    no_ask: float | None
    yes_ask_size: float | None  # contracts available at the Yes ask
    no_ask_size: float | None  # the No ask is the other side of the Yes bid


@dc.dataclass(frozen=True)
class Snapshot:
    status: str  # "ok" | "no_market" | "error"
    deadline: dt.datetime
    fetched_at: dt.datetime
    event_ticker: str | None = None
    quotes: dict[float, Quote] = dc.field(default_factory=dict)
    message: str | None = None


def _cents(value) -> float | None:
    """Kalshi gives prices as dollar strings ("0.9400"); 0 means no order on that side."""
    if value in (None, ""):
        return None
    cents = round(float(value) * 100, 2)
    return cents if cents > 0 else None


def _size(value) -> float | None:
    return None if value in (None, "") else float(value)


def strike_of(floor_strike: float) -> float:
    """``greater than 66099.99`` is ``>= $66,100`` at cent resolution."""
    return round(float(floor_strike) + 0.01, 2)


def parse_events(payload: dict) -> dict[dt.datetime, str]:
    out = {}
    for e in payload.get("events", []):
        strike_date = e.get("strike_date")
        if strike_date and e.get("event_ticker"):
            when = dt.datetime.fromisoformat(strike_date.replace("Z", "+00:00"))
            out[when.astimezone(dt.UTC)] = e["event_ticker"]
    return out


def parse_markets(payload: dict) -> dict[float, Quote]:
    out = {}
    for m in payload.get("markets", []):
        if m.get("strike_type") != "greater" or m.get("floor_strike") is None:
            continue
        if m.get("status") not in (None, "active", "open"):
            continue
        out[strike_of(m["floor_strike"])] = Quote(
            ticker=m["ticker"],
            yes_bid=_cents(m.get("yes_bid_dollars")),
            yes_ask=_cents(m.get("yes_ask_dollars")),
            no_bid=_cents(m.get("no_bid_dollars")),
            no_ask=_cents(m.get("no_ask_dollars")),
            yes_ask_size=_size(m.get("yes_ask_size_fp")),
            no_ask_size=_size(m.get("yes_bid_size_fp")),
        )
    return out


class KalshiClient:
    def __init__(
        self,
        base_url: str = KALSHI_BASE_URL,
        session: rq.Session | None = None,
        spacing_s: float = MIN_REQUEST_SPACING_S,
        sleep=tm.sleep,
        clock=tm.monotonic,
    ):
        self.base_url = base_url.rstrip("/")
        self.session = session or rq.Session()
        self.spacing_s = spacing_s
        self._sleep, self._clock = sleep, clock
        self._last_request: float | None = None
        self._lock = threading.Lock()

    def _wait_turn(self) -> None:
        if self._last_request is not None:
            wait = self.spacing_s - (self._clock() - self._last_request)
            if wait > 0:
                self._sleep(wait)
        self._last_request = self._clock()

    def _get(self, path: str, params: dict) -> dict:
        with self._lock:
            for attempt in range(2):
                self._wait_turn()
                resp = self.session.get(
                    f"{self.base_url}{path}", params=params, timeout=TIMEOUT_S
                )
                if resp.status_code == 429 and attempt == 0:
                    retry_after = resp.headers.get("Retry-After", "")
                    delay = float(retry_after) if retry_after.replace(".", "", 1).isdigit() \
                        else RATE_LIMIT_BACKOFF_S
                    self._sleep(min(delay, 30.0))
                    continue
                resp.raise_for_status()
                return resp.json()
        raise AssertionError("unreachable")

    def open_events(self, series: str = KALSHI_SERIES) -> dict[dt.datetime, str]:
        return parse_events(
            self._get("/events", {"series_ticker": series, "status": "open", "limit": 200})
        )

    def quotes(self, event_ticker: str) -> dict[float, Quote]:
        quotes, cursor = {}, None
        for _ in range(5):  # an event has ~190 strikes: one or two pages
            params = {"event_ticker": event_ticker, "limit": 200}
            if cursor:
                params["cursor"] = cursor
            payload = self._get("/markets", params)
            quotes.update(parse_markets(payload))
            cursor = payload.get("cursor")
            if not cursor:
                break
        return quotes


class KalshiPoller:
    """Keeps a fresh snapshot of Kalshi quotes for the next two hourly deadlines."""

    def __init__(self, client: KalshiClient | None = None):
        self.client = client or KalshiClient()
        self._lock = threading.Lock()
        self._snapshots: dict[dt.datetime, Snapshot] = {}
        self._events: dict[dt.datetime, str] = {}
        self._events_at: dt.datetime | None = None

    def snapshot(self, deadline: dt.datetime) -> Snapshot | None:
        with self._lock:
            return self._snapshots.get(deadline)

    def _refresh_events(self, now: dt.datetime) -> None:
        stale = (
            self._events_at is None
            or (now - self._events_at).total_seconds() >= KALSHI_EVENTS_REFRESH_SECONDS
        )
        if stale:
            self._events = self.client.open_events()
            self._events_at = now

    def poll(self, now: dt.datetime | None = None) -> dict[dt.datetime, Snapshot]:
        now = now or dt.datetime.now(dt.UTC)
        snapshots = {}
        try:
            self._refresh_events(now)
        except (rq.RequestException, ValueError, KeyError) as err:
            message = f"Kalshi unavailable: {err}"
            for which in ("next", "following"):
                d = deadline_for(now, which)
                snapshots[d] = Snapshot("error", d, now, message=message)
        else:
            for which in ("next", "following"):
                d = deadline_for(now, which)
                ticker = self._events.get(d)
                if ticker is None:
                    snapshots[d] = Snapshot("no_market", d, now)
                    continue
                try:
                    snapshots[d] = Snapshot("ok", d, now, ticker, self.client.quotes(ticker))
                except (rq.RequestException, ValueError, KeyError) as err:
                    snapshots[d] = Snapshot("error", d, now, ticker,
                                            message=f"Kalshi unavailable: {err}")
        with self._lock:
            # Keep only current deadlines so memory can't grow.
            self._snapshots = snapshots
        return snapshots

    def run(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self.poll()
            except Exception:  # never let the poller die
                log.exception("Kalshi poll failed")
            stop.wait(KALSHI_POLL_SECONDS)
