import numpy as np
import pandas as pd
import pytest

from freight_rate.backtest import metrics
from freight_rate.data import clean_loads, daily_market_index, great_circle_miles
from freight_rate.model import FreightRateModel
from freight_rate.pipeline import attach_coordinates, city_coordinates

CITIES = {
    "A": (36.99, -84.99),
    "B": (41.31, -85.36),
    "C": (33.75, -84.39),
    "D": (39.10, -94.58),
}


def synthetic_loads(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    names = list(CITIES)
    pu = rng.choice(names, n)
    de = np.array([rng.choice([c for c in names if c != p]) for p in pu])
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 150, n), unit="D")
    df = pd.DataFrame({
        "load_id": [f"TR-{i:06d}" for i in range(n)],
        "pickup": pu,
        "delivery": de,
        "pickup_lat": [CITIES[c][0] for c in pu],
        "pickup_lon": [CITIES[c][1] for c in pu],
        "delivery_lat": [CITIES[c][0] for c in de],
        "delivery_lon": [CITIES[c][1] for c in de],
        "equipment": rng.choice(["Dry Van", "Reefer", "Flatbed"], n),
        "weight": rng.uniform(10_000, 45_000, n),
        "date": dates,
    })
    df["distance"] = great_circle_miles(df) * 1.18
    day_index = 1 + 0.2 * np.sin(np.arange(150) / 10)
    df["market_index"] = day_index[(dates - dates.min()).days] + rng.normal(0, 0.02, n)
    rpm = 2.2 * (df["distance"] / 500) ** -0.2 * df["market_index"] ** 0.15
    df["posted_rate"] = df["distance"] * rpm * rng.lognormal(0, 0.02, n)
    return df


def test_clean_repairs_distance_and_weight():
    df = synthetic_loads(10)
    df.loc[0, "distance"] *= 6
    df.loc[1, "weight"] = -20_000
    df.loc[2, "weight"] = 60_000
    out = clean_loads(df, circuity=1.18)
    assert out.loc[0, "distance_repaired"]
    assert out.loc[0, "distance"] == pytest.approx(df.loc[0, "distance"] / 6, rel=1e-6)
    assert out.loc[1, "weight"] == 20_000
    assert out.loc[2, "weight"] == 47_500


def test_daily_market_index_fills_gaps():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-03"]), "market_index": [1.0, 1.2]})
    daily = daily_market_index(df)
    assert daily.loc["2025-01-02"] == pytest.approx(1.1)


def test_model_recovers_market_elasticity_and_ignores_bad_labels():
    df = synthetic_loads()
    df.loc[:30, "posted_rate"] *= 5  # junk labels
    market = daily_market_index(df)
    model = FreightRateModel().fit(df, market)
    assert model.beta == pytest.approx(0.15, abs=0.05)
    assert model.n_trimmed >= 31

    clean = synthetic_loads(500, seed=1)
    ape = np.abs(model.predict(clean, daily_market_index(clean)) / clean["posted_rate"] - 1)
    assert np.median(ape) < 0.03


def test_attach_coordinates_rejects_unknown_city():
    cities = city_coordinates(synthetic_loads(50))
    with pytest.raises(ValueError):
        attach_coordinates(pd.DataFrame({"pickup": ["A"], "delivery": ["Nowhere"]}), cities)


def test_metrics():
    m = metrics([100, 200], [110, 200])
    assert m["mae"] == 5
    assert m["mape_pct"] == pytest.approx(5)
