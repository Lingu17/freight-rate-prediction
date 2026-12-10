"""Everyday quoting on top of the fitted model.

The pipeline answers "what will these 12,000 loads cost". A pricing desk asks
smaller questions all day: what should I quote Atlanta to Dallas tomorrow,
is this carrier's number reasonable, what margin am I making, how has this
lane moved. ``QuoteEngine`` answers those from the saved model plus the
labelled history, without retraining anything.
"""
from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import clean_loads, daily_market_index, great_circle_miles, read_loads
from .model import EQUIPMENT, FreightRateModel, feature_frame

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "models" / "freight_rate_model.joblib"
FINAL_MODEL_NAME = "decomposed_ensemble"

# Used when reports/backtest_by_fold.csv is missing: the published backtest.
FALLBACK_ACCURACY = {"median_ape_pct": 1.56, "p90_ape_pct": 3.93, "within_5pct": 94.0}


@dataclass
class Quote:
    pickup: str
    delivery: str
    equipment: str
    date: str
    distance: float
    distance_estimated: bool
    weight: float | None
    market_index: float
    market_note: str
    rate: float
    per_mile: float
    low: float
    high: float
    typical_error_pct: float
    breakdown: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def load_accuracy(path: Path = ROOT / "reports" / "backtest_by_fold.csv") -> dict:
    """Mean walk-forward error of the final model, used for quote ranges."""
    if not path.exists():
        return dict(FALLBACK_ACCURACY)
    folds = pd.read_csv(path)
    final = folds[folds["model"] == FINAL_MODEL_NAME]
    if final.empty:
        return dict(FALLBACK_ACCURACY)
    return {k: float(final[k].mean()) for k in FALLBACK_ACCURACY}


def margin(sell: float, cost: float) -> dict:
    """Gross margin of selling at ``sell`` a load that costs ``cost``."""
    if sell <= 0:
        raise ValueError("sell price must be positive")
    profit = sell - cost
    return {"sell": round(sell, 2), "cost": round(cost, 2), "profit": round(profit, 2), "margin_pct": round(100 * profit / sell, 2)}


def price_for_margin(cost: float, target_pct: float) -> float:
    """Sell price that leaves ``target_pct`` gross margin on ``cost``."""
    if not 0 <= target_pct < 100:
        raise ValueError("target margin must be between 0 and 100")
    return round(cost / (1 - target_pct / 100), 2)


def psi(expected, actual, bins: int = 10) -> float:
    """Population stability index of ``actual`` against ``expected``.

    Rule of thumb: < 0.1 stable, 0.1-0.25 worth a look, > 0.25 shifted.
    """
    expected = pd.Series(expected).dropna().to_numpy(dtype=float)
    actual = pd.Series(actual).dropna().to_numpy(dtype=float)
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_status(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    return "stable" if value < 0.1 else "watch" if value < 0.25 else "shifted"


class QuoteEngine:
    def __init__(self, model: FreightRateModel, market: pd.Series, cities: pd.DataFrame,
                 history: pd.DataFrame, accuracy: dict | None = None):
        self.model = model
        self.market = market.sort_index()
        self.cities = cities
        self.history = history
        self.accuracy = accuracy or dict(FALLBACK_ACCURACY)
        self._lookup = {c.lower(): c for c in cities.index}

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_project(cls, model_path: str | Path | None = None, data_dir: str | Path | None = None) -> "QuoteEngine":
        from .pipeline import city_coordinates

        model_path = Path(model_path or DEFAULT_MODEL)
        if not model_path.exists():
            raise FileNotFoundError(
                f"{model_path} not found. Train it once with: python -m freight_rate.pipeline --skip-backtest"
            )
        data = Path(data_dir or ROOT / "data")
        train = read_loads(data / "train_test.csv")
        valid = read_loads(data / "validation.csv")
        return cls(
            FreightRateModel.load(model_path),
            daily_market_index(train, valid),
            city_coordinates(train, valid),
            train,
            load_accuracy(),
        )

    # ----------------------------------------------------------------- cities
    def resolve_city(self, name: str) -> str:
        """Exact, case-insensitive or closest spelling of a known city."""
        key = name.strip().lower()
        if key in self._lookup:
            return self._lookup[key]
        close = difflib.get_close_matches(key, self._lookup, n=1, cutoff=0.75)
        if close:
            return self._lookup[close[0]]
        hint = ", ".join(self.search_cities(name, 3)) or "none"
        raise ValueError(f"unknown city {name!r} (closest: {hint})")

    def search_cities(self, query: str = "", limit: int = 20) -> list[str]:
        q = query.strip().lower()
        names = sorted(self.cities.index)
        if not q:
            return names[:limit]
        starts = [c for c in names if c.lower().startswith(q)]
        contains = [c for c in names if q in c.lower() and c not in starts]
        fuzzy = [self._lookup[m] for m in difflib.get_close_matches(q, self._lookup, n=limit, cutoff=0.6)]
        out = list(dict.fromkeys(starts + contains + fuzzy))
        return out[:limit]

    def estimate_distance(self, pickup: str, delivery: str) -> float:
        """Road miles from coordinates, using the fitted road/crow-flies ratio."""
        row = self._lane_frame(pickup, delivery)
        return float(great_circle_miles(row).iloc[0] * self.model.circuity)

    def _lane_frame(self, pickup: str, delivery: str) -> pd.DataFrame:
        p, d = self.cities.loc[pickup], self.cities.loc[delivery]
        return pd.DataFrame({
            "pickup_lat": [p["lat"]], "pickup_lon": [p["lon"]],
            "delivery_lat": [d["lat"]], "delivery_lon": [d["lon"]],
        })

    # ----------------------------------------------------------------- market
    def market_on(self, date) -> tuple[float, str]:
        """Daily market index for a date, carrying the nearest week forward/back."""
        day = pd.Timestamp(date).normalize()
        first, last = self.market.index.min(), self.market.index.max()
        if day > last:
            return float(self.market.iloc[-7:].mean()), f"after {last:%d %b %Y}: using the last 7-day average"
        if day < first:
            return float(self.market.iloc[:7].mean()), f"before {first:%d %b %Y}: using the first 7-day average"
        return float(self.market.loc[day]), "observed"

    def market_sensitivity(self, pct_change: float) -> float:
        """Percent change in rate for a ``pct_change`` % move in the market index."""
        return 100 * ((1 + pct_change / 100) ** self.model.beta - 1)

    def market_trend(self, days: int = 30) -> pd.DataFrame:
        recent = self.market.iloc[-days:]
        return pd.DataFrame({"market_index": recent.round(4), "7d_avg": recent.rolling(7, min_periods=1).mean().round(4)})

    # ----------------------------------------------------------------- quotes
    def _prepare(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], np.ndarray]:
        df = df.copy()
        df["pickup"] = [self.resolve_city(str(c)) for c in df["pickup"]]
        df["delivery"] = [self.resolve_city(str(c)) for c in df["delivery"]]
        bad_eq = set(df["equipment"]) - set(EQUIPMENT)
        if bad_eq:
            raise ValueError(f"equipment must be one of {EQUIPMENT}, got {sorted(bad_eq)}")
        for end in ("pickup", "delivery"):
            df[f"{end}_lat"] = df[end].map(self.cities["lat"])
            df[f"{end}_lon"] = df[end].map(self.cities["lon"])
        if "weight" not in df:
            df["weight"] = np.nan
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        road = great_circle_miles(df) * self.model.circuity
        given = pd.to_numeric(df["distance"], errors="coerce") if "distance" in df else pd.Series(np.nan, index=df.index)
        estimated = given.isna() | (given <= 0)
        df["distance"] = np.where(estimated, road, given)
        if (df["pickup"] == df["delivery"]).any():
            raise ValueError("pickup and delivery must be different cities")
        looked_up = [self.market_on(d) for d in df["date"]]
        market = pd.Series({d: v for d, (v, _) in zip(df["date"], looked_up)})
        notes = [n for _, n in looked_up]
        return df, market, notes, estimated.to_numpy()

    def quote(self, pickup: str, delivery: str, equipment: str = "Dry Van", weight: float | None = None,
              date=None, distance: float | None = None) -> Quote:
        date = pd.Timestamp(date or pd.Timestamp.today()).normalize()
        frame = pd.DataFrame([{"pickup": pickup, "delivery": delivery, "equipment": equipment,
                               "weight": weight, "date": date, "distance": distance}])
        df, market, notes, estimated = self._prepare(frame)
        rate = float(self.model.predict(df, market)[0])
        mi = float(market.iloc[0])

        cleaned_features = feature_frame(clean_loads(df, self.model.circuity))
        lane = float(np.exp(self.model.trees.predict(cleaned_features)[0]))
        market_factor = mi ** self.model.beta
        level_factor = float(np.exp(self.model.level))
        band = self.accuracy["p90_ape_pct"] / 100
        dist = float(df["distance"].iloc[0])
        return Quote(
            pickup=df["pickup"].iloc[0], delivery=df["delivery"].iloc[0], equipment=equipment,
            date=f"{date:%Y-%m-%d}", distance=round(dist, 1), distance_estimated=bool(estimated[0]),
            weight=None if pd.isna(df["weight"].iloc[0]) else float(df["weight"].iloc[0]),
            market_index=round(mi, 4), market_note=notes[0],
            rate=round(rate, 2), per_mile=round(rate / dist, 3),
            low=round(rate * (1 - band), 2), high=round(rate * (1 + band), 2),
            typical_error_pct=round(self.accuracy["median_ape_pct"], 2),
            breakdown={
                "lane_rate": round(lane, 2),
                "market_adjustment_pct": round(100 * (market_factor - 1), 2),
                "baseline_adjustment_pct": round(100 * (level_factor - 1), 2),
            },
        )

    def quote_frame(self, loads: pd.DataFrame) -> pd.DataFrame:
        """Quote every row of a frame with pickup, delivery, equipment, date (+ optional weight, distance)."""
        missing = {"pickup", "delivery", "equipment", "date"} - set(loads.columns)
        if missing:
            raise ValueError(f"missing columns: {sorted(missing)}")
        df, market, notes, estimated = self._prepare(loads)
        rate = self.model.predict(df, market)
        band = self.accuracy["p90_ape_pct"] / 100
        out = loads.copy()
        out["pickup"], out["delivery"] = df["pickup"].to_numpy(), df["delivery"].to_numpy()
        out["distance_used"] = df["distance"].round(1).to_numpy()
        out["distance_estimated"] = estimated
        out["predicted_rate"] = np.round(rate, 2)
        out["per_mile"] = np.round(rate / df["distance"].to_numpy(), 3)
        out["low"] = np.round(rate * (1 - band), 2)
        out["high"] = np.round(rate * (1 + band), 2)
        out["market_note"] = notes
        return out

    def check_quotes(self, loads: pd.DataFrame, price_col: str = "quoted_rate", tolerance_pct: float = 5.0) -> pd.DataFrame:
        """Compare quoted prices against the model and flag the ones far off."""
        if price_col not in loads:
            raise ValueError(f"column {price_col!r} not found")
        out = self.quote_frame(loads)
        diff = 100 * (out[price_col] / out["predicted_rate"] - 1)
        out["diff_pct"] = diff.round(2)
        out["verdict"] = np.select([diff > tolerance_pct, diff < -tolerance_pct], ["above market", "below market"], "fair")
        return out

    # ---------------------------------------------------------------- history
    def lane_history(self, pickup: str, delivery: str, equipment: str | None = None) -> dict:
        pickup, delivery = self.resolve_city(pickup), self.resolve_city(delivery)
        h = self.history[(self.history["pickup"] == pickup) & (self.history["delivery"] == delivery)]
        if equipment:
            h = h[h["equipment"] == equipment]
        result = {"pickup": pickup, "delivery": delivery, "equipment": equipment or "all", "loads": int(len(h))}
        if h.empty:
            return result
        rpm = h["posted_rate"] / h["distance"]
        monthly = h.assign(month=h["date"].dt.to_period("M").astype(str), rpm=rpm).groupby("month").agg(
            loads=("posted_rate", "size"), median_rate=("posted_rate", "median"), median_per_mile=("rpm", "median")
        ).round(2)
        result.update({
            "median_rate": round(float(h["posted_rate"].median()), 2),
            "median_per_mile": round(float(rpm.median()), 3),
            "p10_rate": round(float(h["posted_rate"].quantile(0.1)), 2),
            "p90_rate": round(float(h["posted_rate"].quantile(0.9)), 2),
            "first": f"{h['date'].min():%Y-%m-%d}",
            "last": f"{h['date'].max():%Y-%m-%d}",
            "by_equipment": h["equipment"].value_counts().to_dict(),
            "monthly": monthly.reset_index().to_dict("records"),
        })
        return result

    def busiest_lanes(self, limit: int = 10) -> pd.DataFrame:
        h = self.history
        return (
            h.assign(rpm=h["posted_rate"] / h["distance"])
            .groupby(["pickup", "delivery"])
            .agg(loads=("posted_rate", "size"), median_rate=("posted_rate", "median"), median_per_mile=("rpm", "median"))
            .sort_values("loads", ascending=False)
            .head(limit)
            .round(2)
            .reset_index()
        )

    # ------------------------------------------------------------------ drift
    def drift_report(self, loads: pd.DataFrame) -> pd.DataFrame:
        """How far a new batch of loads sits from the training data."""
        rows = []
        for col in ("distance", "weight", "market_index"):
            if col in loads and col in self.history:
                v = psi(self.history[col], loads[col])
                rows.append({"feature": col, "psi": round(v, 3), "status": drift_status(v)})
        if "equipment" in loads:
            base = self.history["equipment"].value_counts(normalize=True)
            new = loads["equipment"].value_counts(normalize=True).reindex(base.index, fill_value=0)
            e, a = np.clip(base.to_numpy(), 1e-6, None), np.clip(new.to_numpy(), 1e-6, None)
            v = float(np.sum((a - e) * np.log(a / e)))
            rows.append({"feature": "equipment mix", "psi": round(v, 3), "status": drift_status(v)})
        if {"pickup", "delivery"} <= set(loads.columns):
            known = set(self.cities.index)
            new_cities = sorted((set(loads["pickup"]) | set(loads["delivery"])) - set(self.history["pickup"]) - set(self.history["delivery"]))
            unknown = sorted(c for c in new_cities if c not in known)
            rows.append({"feature": "cities not in training", "psi": len(new_cities), "status": "coordinates known" if not unknown else f"no coordinates: {unknown[:5]}"})
        return pd.DataFrame(rows)
