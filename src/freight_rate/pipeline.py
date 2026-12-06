"""End-to-end run: backtest, fit on all labelled data, write the submission files.

    python -m freight_rate.pipeline            # full run incl. backtest
    python -m freight_rate.pipeline --skip-backtest
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest import run_backtest
from .data import daily_market_index, read_loads
from .model import FreightRateModel

ROOT = Path(__file__).resolve().parents[2]


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """One lat/lon per city. Coordinates are consistent across every file."""
    parts = []
    for f in frames:
        for end in ("pickup", "delivery"):
            parts.append(f[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def attach_coordinates(df: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for end in ("pickup", "delivery"):
        missing = set(out[end]) - set(cities.index)
        if missing:
            raise ValueError(f"no coordinates for {end} cities: {sorted(missing)}")
        out[f"{end}_lat"] = out[end].map(cities["lat"])
        out[f"{end}_lon"] = out[end].map(cities["lon"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--out-dir", type=Path, default=ROOT)
    ap.add_argument("--skip-backtest", action="store_true")
    args = ap.parse_args()

    data = args.data_dir
    train = read_loads(data / "train_test.csv")
    valid = read_loads(data / "validation.csv")
    market = daily_market_index(train, valid)

    reports = args.out_dir / "reports"
    reports.mkdir(exist_ok=True)

    if not args.skip_backtest:
        scores, fold_preds = run_backtest(train, market)
        scores.to_csv(reports / "backtest_by_fold.csv", index=False)
        fold_preds.to_csv(reports / "backtest_predictions.csv", index=False)
        summary = scores.groupby("model")[["mae", "mape_pct", "median_ape_pct", "p90_ape_pct", "within_5pct"]].mean()
        print("\nWalk-forward backtest (mean over Jul-Oct folds)")
        print(summary.round(2).sort_values("mae").to_string())

    model = FreightRateModel().fit(train, market)
    model.save(args.out_dir / "models" / "freight_rate_model.joblib")
    print(
        f"\nFitted on {len(train):,} loads | trimmed {model.n_trimmed} bad labels | "
        f"market beta={model.beta:.3f} | level={model.level:+.4f}"
    )

    template = pd.read_csv(data / "validation_predictions_template.csv")
    pred = pd.Series(model.predict(valid, market), index=valid["load_id"]).round(2)
    template["predicted_rate"] = template["load_id"].map(pred)
    if template["predicted_rate"].isna().any() or len(template) != len(valid):
        raise RuntimeError("validation predictions do not line up with the template")
    template.to_csv(args.out_dir / "validation_predictions.csv", index=False)

    dec_path = data / "december_chart_inputs.csv"
    december = pd.read_csv(dec_path)
    dec_loads = attach_coordinates(
        december.assign(date=pd.to_datetime(december["date"])), city_coordinates(train, valid)
    )
    december["predicted_rate"] = model.predict(dec_loads, market).round(2)
    december.to_csv(dec_path, index=False)

    (reports / "model_summary.json").write_text(
        json.dumps(
            {
                "train_rows": len(train),
                "trimmed_labels": model.n_trimmed,
                "market_beta": model.beta,
                "baseline_level": model.level,
                "circuity_factor": model.circuity,
                "monthly_level": {str(k): v for k, v in model.monthly_level.items()},
                "validation_pred_mean": float(template["predicted_rate"].mean()),
                "december_pred_range": [float(december["predicted_rate"].min()), float(december["predicted_rate"].max())],
            },
            indent=2,
        )
    )
    print(f"Wrote {len(template):,} validation predictions and 31 December predictions.")


if __name__ == "__main__":
    main()
