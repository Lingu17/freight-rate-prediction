"""Freight rate model.

log(rate) = f(lane, distance, equipment, weight)      # GBM ensemble, time-invariant
          + beta * log(daily market index)             # market sensitivity
          + level                                      # slow baseline drift

The split matters because tree models cannot extrapolate. Fed the market index
directly, a GBM memorises "index 1.25 means May prices" and breaks when the
index and the underlying level move apart (which happens in Jan vs Sep). With
the decomposition, the trees only see stable lane economics, the market effect
is a single elasticity estimated *within* months, and the baseline level is
taken from the most recent months.

f is the average (in log space) of LightGBM, XGBoost and CatBoost. On their own
they score within ~0.07pp of each other in the backtest, but their errors aren't
the same, so averaging them gives a small, consistent gain on every fold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import catboost as cb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .data import circuity_factor, clean_loads, great_circle_miles

FEATURES = [
    "log_distance",
    "equipment",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "log_great_circle",
    "circuity",
    "bearing",
    "d_lat",
    "d_lon",
]
EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]

# L1-type losses throughout: rates have a fat tail of mispriced/odd loads.
GBM_PARAMS = dict(
    objective="l1",
    n_estimators=2000,
    learning_rate=0.02,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)
XGB_PARAMS = dict(
    objective="reg:absoluteerror",
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=7,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    enable_categorical=True,
)
CATBOOST_PARAMS = dict(loss_function="MAE", iterations=2000, learning_rate=0.05, depth=8, verbose=0, allow_writing_files=False)


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Lane geometry + load attributes. Expects an already-cleaned frame."""
    X = df[["weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].copy()
    gc = great_circle_miles(df)
    X["log_distance"] = np.log(df["distance"])
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT)
    X["log_great_circle"] = np.log(gc)
    X["circuity"] = df["distance"] / gc  # mountain / coastal routes run longer than the crow flies
    X["d_lat"] = df["delivery_lat"] - df["pickup_lat"]
    X["d_lon"] = df["delivery_lon"] - df["pickup_lon"]
    X["bearing"] = np.arctan2(X["d_lat"], X["d_lon"])  # headhaul vs backhaul direction
    return X[FEATURES]


def make_learner(name: str, seed: int):
    if name == "lightgbm":
        return lgb.LGBMRegressor(**GBM_PARAMS, random_state=seed)
    if name == "xgboost":
        return xgb.XGBRegressor(**XGB_PARAMS, random_state=seed)
    if name == "catboost":
        return cb.CatBoostRegressor(**CATBOOST_PARAMS, random_seed=seed, cat_features=["equipment"])
    raise ValueError(f"unknown learner {name!r}")


class LogSpaceEnsemble:
    """Equal-weight average of several regressors trained on the same target."""

    def __init__(self, names: tuple[str, ...], seed: int):
        self.models = {n: make_learner(n, seed) for n in names}

    @staticmethod
    def _input(name, X):
        # CatBoost wants plain strings for categoricals
        return X.assign(equipment=X["equipment"].astype(str)) if name == "catboost" else X

    def fit(self, X, y):
        for name, m in self.models.items():
            m.fit(self._input(name, X), y)
        return self

    def predict(self, X):
        return np.mean([m.predict(self._input(n, X)) for n, m in self.models.items()], axis=0)


@dataclass
class FreightRateModel:
    learners: tuple[str, ...] = ("lightgbm", "xgboost", "catboost")
    level_months: int = 3          # months used to set the current baseline level
    outlier_log_resid: float = 0.4  # ~±50% off the fitted price -> treated as bad label
    n_passes: int = 3
    seed: int = 7

    trees: LogSpaceEnsemble | None = field(default=None, init=False)
    beta: float = field(default=0.0, init=False)
    level: float = field(default=0.0, init=False)
    circuity: float = field(default=1.18, init=False)
    monthly_level: pd.Series | None = field(default=None, init=False)
    n_trimmed: int = field(default=0, init=False)

    def fit(self, loads: pd.DataFrame, market: pd.Series) -> "FreightRateModel":
        self.circuity = circuity_factor(loads)
        df = clean_loads(loads, self.circuity)
        X = feature_frame(df)
        y = np.log(df["posted_rate"].to_numpy())
        log_mi = np.log(df["date"].map(market).to_numpy())
        month = df["date"].dt.to_period("M").to_numpy()
        dates = df["date"].to_numpy()

        offset = np.zeros(len(df))
        keep = np.ones(len(df), dtype=bool)
        for i in range(self.n_passes):
            # only the final pass needs the full ensemble; earlier passes just
            # have to get the market offset and outlier mask right
            names = self.learners if i == self.n_passes - 1 else self.learners[:1]
            self.trees = LogSpaceEnsemble(names, self.seed).fit(X[keep], y[keep] - offset[keep])
            resid = y - self.trees.predict(X)
            offset = self._fit_market(resid[keep], log_mi[keep], dates[keep], month[keep], log_mi, month)
            if i == 0:
                keep = np.abs(resid - offset) < self.outlier_log_resid
                self.n_trimmed = int((~keep).sum())

        self.level = float(self.monthly_level.iloc[-self.level_months:].mean())
        return self

    def _fit_market(self, resid, log_mi, dates, month, log_mi_all, month_all):
        """Estimate beta and the per-month level from daily median residuals."""
        day = (
            pd.DataFrame({"r": resid, "lmi": log_mi, "date": dates, "month": month})
            .groupby("date")
            .agg(r=("r", "median"), lmi=("lmi", "first"), month=("month", "first"))
        )
        # within-month variation only, so the slow drift can't leak into beta
        demean = lambda s: s - s.groupby(day["month"]).transform("mean")
        self.beta = float(np.polyfit(demean(day["lmi"]), demean(day["r"]), 1)[0])
        self.monthly_level = (day["r"] - self.beta * day["lmi"]).groupby(day["month"]).mean()
        return self.beta * log_mi_all + pd.Series(month_all).map(self.monthly_level).to_numpy()

    def predict(self, loads: pd.DataFrame, market: pd.Series) -> np.ndarray:
        df = clean_loads(loads, self.circuity)
        log_mi = np.log(df["date"].map(market).to_numpy())
        if np.isnan(log_mi).any():
            raise ValueError("market index missing for some prediction dates")
        return np.exp(self.trees.predict(feature_frame(df)) + self.beta * log_mi + self.level)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "FreightRateModel":
        return joblib.load(path)
