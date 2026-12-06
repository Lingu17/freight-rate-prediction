"""Loading and cleaning of the raw load files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_MI = 3958.8
MAX_WEIGHT_LB = 47_500

# Road miles are ~18% longer than great-circle miles on this data. Anything
# past 1.4x is not a detour, it's a bad distance value (some are 9x).
DISTANCE_RATIO_LIMIT = 1.4


def read_loads(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def great_circle_miles(df: pd.DataFrame) -> pd.Series:
    lat1, lon1, lat2, lon2 = (
        np.radians(df[c]) for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon")
    )
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return pd.Series(2 * EARTH_RADIUS_MI * np.arcsin(np.sqrt(h)), index=df.index)


def circuity_factor(df: pd.DataFrame) -> float:
    """Typical road-miles / great-circle-miles ratio, ignoring corrupted rows."""
    ratio = df["distance"] / great_circle_miles(df)
    return float(ratio[ratio < DISTANCE_RATIO_LIMIT].median())


def clean_loads(df: pd.DataFrame, circuity: float) -> pd.DataFrame:
    """Repair the data-quality problems found during EDA.

    - distance: ~1.7% of rows are inflated well beyond any plausible route.
      Those are rebuilt from the coordinates using the fitted circuity factor.
    - weight: a few hundred values are negative with the same magnitudes as
      the positive ones (sign flip), and the max is a hard cap at 47,500 lb.
      Missing weights stay NaN; the GBM routes them on its own.
    """
    out = df.copy()
    gc = great_circle_miles(out)
    bad = out["distance"] / gc > DISTANCE_RATIO_LIMIT
    out["distance_repaired"] = bad
    out["distance"] = np.where(bad, gc * circuity, out["distance"])
    out["weight"] = out["weight"].abs().clip(upper=MAX_WEIGHT_LB)
    return out


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Average market_index per calendar day across every load we can see.

    The per-load value is the daily level plus noise that carries no
    information about the rate (corr ~0.02), while the daily mean tracks the
    day's rate level closely (corr ~0.95 within a month). Unlabeled files are
    included on purpose: market_index is an input, not a target.
    """
    rows = pd.concat([f[["date", "market_index"]] for f in frames])
    daily = rows.groupby("date")["market_index"].mean()
    return daily.asfreq("D").interpolate(limit_direction="both")
