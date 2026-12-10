import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from freight_rate.cli import main
from freight_rate.data import daily_market_index
from freight_rate.model import FreightRateModel
from freight_rate.pipeline import city_coordinates
from freight_rate.quote import QuoteEngine, margin, price_for_margin, psi
from freight_rate.web import make_handler
from test_pipeline import CITIES, synthetic_loads

CITY_NAMES = {"A": "Atlanta", "B": "Fort Wayne", "C": "Columbus", "D": "Kansas City"}


@pytest.fixture(scope="module")
def engine():
    df = synthetic_loads(2000)
    for end in ("pickup", "delivery"):
        df[end] = df[end].map(CITY_NAMES)
    market = daily_market_index(df)
    model = FreightRateModel(learners=("lightgbm",), n_passes=2).fit(df, market)
    accuracy = {"median_ape_pct": 1.5, "p90_ape_pct": 4.0, "within_5pct": 94.0}
    return QuoteEngine(model, market, city_coordinates(df), df, accuracy)


def test_quote_matches_history_and_has_range(engine):
    q = engine.quote("atlanta", "Fort Wayne", "Dry Van", 30000, "2025-02-01")
    hist = engine.lane_history("Atlanta", "Fort Wayne")
    assert q.pickup == "Atlanta" and q.distance_estimated
    assert q.low < q.rate < q.high
    assert q.high / q.rate == pytest.approx(1.04, abs=1e-3)
    assert q.rate == pytest.approx(hist["median_rate"], rel=0.08)
    assert q.breakdown["lane_rate"] > 0


def test_typos_are_corrected_and_unknown_cities_rejected(engine):
    assert engine.resolve_city("Kansas Citty") == "Kansas City"
    assert engine.search_cities("col") == ["Columbus"]
    with pytest.raises(ValueError, match="unknown city"):
        engine.quote("Nowhere", "Atlanta")
    with pytest.raises(ValueError, match="different"):
        engine.quote("Atlanta", "atlanta")


def test_dates_outside_market_history_use_recent_average(engine):
    value, note = engine.market_on("2030-01-01")
    assert value == pytest.approx(engine.market.iloc[-7:].mean())
    assert note.startswith("after")


def test_given_distance_is_used(engine):
    a = engine.quote("Atlanta", "Columbus", date="2025-03-01")
    b = engine.quote("Atlanta", "Columbus", date="2025-03-01", distance=a.distance * 1.3)
    assert not b.distance_estimated and b.distance == pytest.approx(a.distance * 1.3, rel=1e-3)


def test_batch_and_check(engine):
    loads = pd.DataFrame({
        "pickup": ["Atlanta", "Columbus", "Kansas City"],
        "delivery": ["Columbus", "Atlanta", "Fort Wayne"],
        "equipment": ["Dry Van", "Reefer", "Flatbed"],
        "date": ["2025-02-01"] * 3,
    })
    out = engine.quote_frame(loads)
    assert out["predicted_rate"].gt(0).all() and out["distance_estimated"].all()
    loads["quoted_rate"] = out["predicted_rate"] * np.array([1.0, 1.2, 0.8])
    checked = engine.check_quotes(loads, tolerance_pct=5)
    assert checked["verdict"].tolist() == ["fair", "above market", "below market"]


def test_margin_helpers():
    assert margin(2000, 1700) == {"sell": 2000, "cost": 1700, "profit": 300, "margin_pct": 15.0}
    assert price_for_margin(1700, 15) == 2000
    with pytest.raises(ValueError):
        price_for_margin(100, 100)


def test_market_sensitivity_uses_elasticity(engine):
    expected = 100 * (1.05 ** engine.model.beta - 1)
    assert engine.market_sensitivity(5) == pytest.approx(expected)


def test_psi_flags_shift():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, 5000)
    assert psi(base, rng.normal(0, 1, 5000)) < 0.1
    assert psi(base, rng.normal(1.5, 1, 5000)) > 0.25


def test_drift_report_and_lanes(engine):
    report = engine.drift_report(engine.history.head(500))
    assert set(report["feature"]) >= {"distance", "weight", "equipment mix"}
    top = engine.busiest_lanes(3)
    assert len(top) == 3 and top["loads"].is_monotonic_decreasing


def test_cli_margin_runs_without_model(capsys):
    assert main(["margin", "--cost", "1700", "--target", "15"]) == 0
    assert "$2,000.00" in capsys.readouterr().out


def test_web_api(engine):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(engine))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        q = json.load(urllib.request.urlopen(f"{base}/api/quote?pickup=Atlanta&delivery=Columbus&date=2025-02-01"))
        assert q["rate"] > 0
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "Freight Quote Desk" in page
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(f"{base}/api/quote?pickup=Atlanta")
        assert err.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
