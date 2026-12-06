"""Walk-forward backtest.

The final predictions are for Nov-Dec, strictly after every labelled load, so a
random K-fold split would be optimistic: loads from the same day and lane would
sit on both sides of the split. Each fold here trains on everything before a
month and scores that month, the same shape as the real task.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import circuity_factor, clean_loads
from .model import GBM_PARAMS, FreightRateModel, feature_frame

FOLD_MONTHS = ["2025-07", "2025-08", "2025-09", "2025-10"]


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "mae": float(np.mean(np.abs(y_pred - y_true))),
        "rmse": float(np.sqrt(np.mean((y_pred - y_true) ** 2))),
        "mape_pct": float(ape.mean() * 100),
        "median_ape_pct": float(np.median(ape) * 100),
        "p90_ape_pct": float(np.quantile(ape, 0.9) * 100),
        "within_5pct": float((ape <= 0.05).mean() * 100),
    }


def lane_rpm_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """What a pricing desk does by hand: lane median $/mile x miles.

    Lanes never seen in training fall back to equipment x distance band.
    """
    c = circuity_factor(train)
    train, test = clean_loads(train, c), clean_loads(test, c)
    bands = [0, 250, 500, 1000, 1500, 2000, np.inf]
    for df in (train, test):
        df["band"] = pd.cut(df["distance"], bands)
    train["rpm"] = train["posted_rate"] / train["distance"]

    lane = train.groupby(["pickup", "delivery", "equipment"])["rpm"].median().rename("lane_rpm")
    band = train.groupby(["equipment", "band"], observed=True)["rpm"].median().rename("band_rpm")
    t = test.join(lane, on=["pickup", "delivery", "equipment"]).join(band, on=["equipment", "band"])
    return (t["lane_rpm"].fillna(t["band_rpm"]) * t["distance"]).to_numpy()


def plain_gbm(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Same features and LightGBM settings plus raw market_index and quote_signal, no decomposition."""
    c = circuity_factor(train)
    train, test = clean_loads(train, c), clean_loads(test, c)
    cols = ["market_index", "quote_signal"]
    Xtr = pd.concat([feature_frame(train), train[cols]], axis=1)
    Xte = pd.concat([feature_frame(test), test[cols]], axis=1)
    gbm = lgb.LGBMRegressor(**GBM_PARAMS, random_state=7).fit(Xtr, np.log(train["posted_rate"]))
    return np.exp(gbm.predict(Xte))


def run_backtest(loads: pd.DataFrame, market: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, preds = [], []
    for month in FOLD_MONTHS:
        start = pd.Timestamp(month)
        end = start + pd.offsets.MonthBegin(1)
        train = loads[loads["date"] < start]
        test = loads[(loads["date"] >= start) & (loads["date"] < end)]

        candidates = {
            "lane_rpm_baseline": lane_rpm_baseline(train, test),
            "plain_gbm": plain_gbm(train, test),
            "decomposed_lightgbm": FreightRateModel(learners=("lightgbm",)).fit(train, market).predict(test, market),
            "decomposed_ensemble": FreightRateModel().fit(train, market).predict(test, market),
        }
        for name, p in candidates.items():
            rows.append({"fold": month, "model": name, "n": len(test), **metrics(test["posted_rate"], p)})
        preds.append(test[["load_id", "date", "posted_rate"]].assign(predicted_rate=candidates["decomposed_ensemble"]))

    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)
