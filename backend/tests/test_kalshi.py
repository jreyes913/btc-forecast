"""Kalshi read-only integration: parsing, annotation and failure handling (offline).

Fixtures are trimmed copies of real /events and /markets responses.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests as rq

from src.services.kalshi import (
    KalshiClient,
    KalshiPoller,
    Quote,
    Snapshot,
    parse_events,
    parse_markets,
    strike_of,
)
from src.services.ladder import annotate_with_kalshi, build_ladder

FIXTURES = Path(__file__).resolve().parent / "fixtures"
EVENTS = json.loads((FIXTURES / "kalshi_events.json").read_text())
MARKETS = json.loads((FIXTURES / "kalshi_markets.json").read_text())
DEADLINE = dt.datetime(2026, 11, 14, 3, 0, tzinfo=dt.UTC)  # "Nov 13 at 10pm EST"


def test_strike_and_price_parsing():
    assert strike_of(66099.99) == 66100.0
    quotes = parse_markets(MARKETS)
    q = quotes[66100.0]
    assert q.ticker == "KXBTCD-26NOV1322-T66099.99"
    assert (q.yes_bid, q.yes_ask, q.no_bid, q.no_ask) == (94.0, 95.0, 5.0, 6.0)
    assert q.yes_ask_size == 1605.0 and q.no_ask_size == 380.0
    assert all(k % 100 == 0 for k in quotes)


def test_events_match_deadlines_by_strike_date():
    events = parse_events(EVENTS)
    assert events[DEADLINE] == "KXBTCD-26NOV1322"


class FakeResponse:
    def __init__(self, payload=None, status=200, headers=None):
        self.payload, self.status_code, self.headers = payload, status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise rq.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses):
    return KalshiClient(session=FakeSession(responses), sleep=lambda s: None)


NOW = dt.datetime(2026, 11, 14, 2, 31, tzinfo=dt.UTC)  # next = 03:00, following = 04:00


def test_poller_ok_and_no_market():
    c = client([FakeResponse(EVENTS), FakeResponse(MARKETS)])
    snaps = KalshiPoller(c).poll(NOW)
    assert snaps[DEADLINE].status == "ok" and snaps[DEADLINE].event_ticker == "KXBTCD-26NOV1322"
    assert len(snaps[DEADLINE].quotes) == len(MARKETS["markets"])
    following = DEADLINE + dt.timedelta(hours=1)
    assert snaps[following].status == "no_market"


@pytest.mark.parametrize(
    "responses",
    [
        [rq.ConnectionError("down")],
        [FakeResponse(status=500)],
        [FakeResponse(ValueError("bad json"))],
    ],
)
def test_poller_errors_become_status_not_exceptions(responses):
    snaps = KalshiPoller(client(responses)).poll(NOW)
    assert {s.status for s in snaps.values()} == {"error"}
    assert all("Kalshi unavailable" in s.message for s in snaps.values())


def test_rate_limit_backs_off_once_then_succeeds():
    slept = []
    session = FakeSession([FakeResponse(status=429, headers={"Retry-After": "2"}),
                           FakeResponse(EVENTS)])
    c = KalshiClient(session=session, sleep=slept.append)
    assert c.open_events()[DEADLINE] == "KXBTCD-26NOV1322"
    assert 2.0 in slept and len(session.calls) == 2


def test_requests_are_spaced_out():
    slept, clock = [], iter([0.0, 0.2, 0.2])  # 1st request at 0.0; 2nd comes 0.2s later
    session = FakeSession([FakeResponse(EVENTS), FakeResponse(EVENTS)])
    c = KalshiClient(session=session, spacing_s=1.5, sleep=slept.append,
                     clock=lambda: next(clock))
    c.open_events()
    c.open_events()
    assert slept and abs(slept[0] - 1.3) < 1e-9


@pytest.fixture(scope="module")
def ladder_at_deadline():
    from src.services.quant import fit_and_forecast
    from src.settings import FACTOR_PRODUCTS, TARGET

    g = np.random.default_rng(3)
    n = 72 * 60
    f = g.standard_normal(n) * 5.0
    rets = {TARGET: 0.9 * f + g.standard_normal(n) * 3.0}
    for i, p in enumerate(FACTOR_PRODUCTS):
        rets[p] = (1.0 + 0.2 * i) * f + g.standard_normal(n) * 4.0
    idx = pd.date_range(end="2026-11-14 02:29", periods=n, freq="1min", tz="UTC")
    closes = 67_100 * np.exp(pd.DataFrame(rets, index=idx).cumsum() / 1e4)
    closes = closes / closes.iloc[-1] * 67_100  # end exactly at the Kalshi money strike
    cone = fit_and_forecast(closes, TARGET, FACTOR_PRODUCTS, 120, n_sims=2000, seed=1)
    return build_ladder(cone, NOW, None, "next", step=100.0, edge=10.0)


def test_annotation_adds_asks_edges_and_signals(ladder_at_deadline):
    import copy

    ladder = copy.deepcopy(ladder_at_deadline)
    snap = Snapshot("ok", DEADLINE, NOW, "KXBTCD-26NOV1322", parse_markets(MARKETS))
    out = annotate_with_kalshi(ladder, snap, NOW + dt.timedelta(seconds=5), 60)
    assert out["kalshi"]["status"] == "ok" and out["kalshi"]["matched_strikes"] > 0
    for r in out["rows"]:
        q = snap.quotes.get(r["strike"])
        if q is None:
            assert r["kalshi_yes_ask"] is None and r["signal"] is None
            continue
        assert r["kalshi_yes_ask"] == q.yes_ask
        if q.yes_ask is not None:
            assert r["edge_yes"] == round(r["p_above"] * 100 - q.yes_ask, 1)
        wants_yes = (q.yes_ask is not None and r["max_yes_cents"] is not None
                     and q.yes_ask <= r["max_yes_cents"])
        wants_no = (q.no_ask is not None and r["max_no_cents"] is not None
                    and q.no_ask <= r["max_no_cents"])
        expected = "yes" if wants_yes else ("no" if wants_no else None)
        assert r["signal"] == expected


def test_signal_fires_when_ask_is_cheap(ladder_at_deadline):
    import copy

    ladder = copy.deepcopy(ladder_at_deadline)
    row = next(r for r in ladder["rows"] if r["max_yes_cents"] and r["max_yes_cents"] > 20)
    cheap = {row["strike"]: Quote("T", None, row["max_yes_cents"] - 1, None, 99.0, 10, 10)}
    out = annotate_with_kalshi(ladder, Snapshot("ok", DEADLINE, NOW, "E", cheap), NOW, 60)
    hit = next(r for r in out["rows"] if r["strike"] == row["strike"])
    assert hit["signal"] == "yes" and hit["edge_yes"] > ladder["edge_points"]


def test_stale_snapshot_shows_prices_but_no_signals(ladder_at_deadline):
    import copy

    ladder = copy.deepcopy(ladder_at_deadline)
    row = next(r for r in ladder["rows"] if r["max_yes_cents"] and r["max_yes_cents"] > 20)
    cheap = {row["strike"]: Quote("T", None, 1.0, None, 99.0, 10, 10)}
    snap = Snapshot("ok", DEADLINE, NOW, "E", cheap)
    out = annotate_with_kalshi(ladder, snap, NOW + dt.timedelta(seconds=90), 60)
    assert out["kalshi"]["status"] == "stale"
    hit = next(r for r in out["rows"] if r["strike"] == row["strike"])
    assert hit["kalshi_yes_ask"] == 1.0 and hit["signal"] is None


def test_missing_snapshot_and_error_status(ladder_at_deadline):
    import copy

    out = annotate_with_kalshi(copy.deepcopy(ladder_at_deadline), None, NOW, 60)
    assert out["kalshi"]["status"] == "pending"
    err = Snapshot("error", DEADLINE, NOW, message="Kalshi unavailable: down")
    out = annotate_with_kalshi(copy.deepcopy(ladder_at_deadline), err, NOW, 60)
    assert out["kalshi"]["status"] == "error" and "down" in out["kalshi"]["message"]
    assert all(r["signal"] is None for r in out["rows"])
