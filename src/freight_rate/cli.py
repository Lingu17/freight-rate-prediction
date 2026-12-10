"""Command line for day-to-day pricing work.

    freight quote Atlanta Dallas --equipment Reefer --weight 38000 --date 2025-12-15
    freight batch loads.csv -o quoted.csv
    freight check carrier_offers.csv --price-col offer --tolerance 4
    freight lane Atlanta Dallas
    freight lanes --top 15
    freight cities sav
    freight margin --cost 1450 --sell 1700
    freight margin --cost 1450 --target 15
    freight market --days 14 --what-if 5
    freight drift new_week.csv
    freight serve --port 8000
"""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .model import EQUIPMENT
from .quote import QuoteEngine, margin, price_for_margin


def money(x: float) -> str:
    return f"${x:,.2f}"


def print_quote(q) -> None:
    est = " (estimated from coordinates)" if q.distance_estimated else ""
    print(f"{q.pickup} -> {q.delivery} | {q.equipment} | {q.date}")
    print(f"  distance      {q.distance:,.1f} mi{est}")
    print(f"  rate          {money(q.rate)}  ({money(q.per_mile)}/mi)")
    print(f"  likely range  {money(q.low)} - {money(q.high)}  (9 in 10 backtest loads fell inside)")
    print(f"  market index  {q.market_index}  [{q.market_note}]")
    b = q.breakdown
    print(f"  breakdown     lane {money(b['lane_rate'])}, market {b['market_adjustment_pct']:+.2f}%, "
          f"baseline {b['baseline_adjustment_pct']:+.2f}%")


def read_table(path: str) -> pd.DataFrame:
    return pd.read_csv(sys.stdin if path == "-" else path)


def write_table(df: pd.DataFrame, path: str | None) -> None:
    if path:
        df.to_csv(path, index=False)
        print(f"wrote {len(df):,} rows to {path}")
    else:
        print(df.to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="freight", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="path to a saved model (default models/freight_rate_model.joblib)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("quote", help="price one load")
    q.add_argument("pickup")
    q.add_argument("delivery")
    q.add_argument("--equipment", default="Dry Van", choices=EQUIPMENT)
    q.add_argument("--weight", type=float)
    q.add_argument("--date", help="YYYY-MM-DD (default today)")
    q.add_argument("--distance", type=float, help="road miles; estimated from coordinates if omitted")
    q.add_argument("--json", action="store_true")

    b = sub.add_parser("batch", help="price every row of a CSV")
    b.add_argument("csv", help="needs pickup, delivery, equipment, date; optional weight, distance ('-' for stdin)")
    b.add_argument("-o", "--output")

    c = sub.add_parser("check", help="flag offers far from the model price")
    c.add_argument("csv")
    c.add_argument("--price-col", default="quoted_rate")
    c.add_argument("--tolerance", type=float, default=5.0, help="percent (default 5)")
    c.add_argument("-o", "--output")

    ln = sub.add_parser("lane", help="history of one lane")
    ln.add_argument("pickup")
    ln.add_argument("delivery")
    ln.add_argument("--equipment", choices=EQUIPMENT)
    ln.add_argument("--json", action="store_true")

    top = sub.add_parser("lanes", help="busiest lanes in the history")
    top.add_argument("--top", type=int, default=10)

    ci = sub.add_parser("cities", help="search known cities")
    ci.add_argument("query", nargs="?", default="")
    ci.add_argument("--limit", type=int, default=20)

    m = sub.add_parser("margin", help="margin on a load, or the price for a target margin")
    m.add_argument("--cost", type=float, required=True)
    g = m.add_mutually_exclusive_group(required=True)
    g.add_argument("--sell", type=float)
    g.add_argument("--target", type=float, help="target margin percent")

    mk = sub.add_parser("market", help="recent market index and what-if")
    mk.add_argument("--days", type=int, default=14)
    mk.add_argument("--what-if", type=float, default=5.0, help="market move in percent")

    d = sub.add_parser("drift", help="compare a new batch of loads with the training data")
    d.add_argument("csv")

    s = sub.add_parser("serve", help="local quoting page and JSON API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # margin needs no model, so it works before the first training run
    if args.cmd == "margin":
        if args.sell is not None:
            r = margin(args.sell, args.cost)
            print(f"sell {money(r['sell'])} | cost {money(r['cost'])} | profit {money(r['profit'])} | margin {r['margin_pct']:.2f}%")
        else:
            print(f"sell at {money(price_for_margin(args.cost, args.target))} for a {args.target:g}% margin on {money(args.cost)}")
        return 0

    try:
        engine = QuoteEngine.from_project(args.model)
        if args.cmd == "quote":
            q = engine.quote(args.pickup, args.delivery, args.equipment, args.weight, args.date, args.distance)
            print(json.dumps(q.to_dict(), indent=2)) if args.json else print_quote(q)
        elif args.cmd == "batch":
            write_table(engine.quote_frame(read_table(args.csv)), args.output)
        elif args.cmd == "check":
            out = engine.check_quotes(read_table(args.csv), args.price_col, args.tolerance)
            counts = out["verdict"].value_counts().to_dict()
            write_table(out, args.output)
            print("summary: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
        elif args.cmd == "lane":
            h = engine.lane_history(args.pickup, args.delivery, args.equipment)
            if args.json:
                print(json.dumps(h, indent=2))
            elif not h["loads"]:
                print(f"no history for {h['pickup']} -> {h['delivery']}; `freight quote` still works from coordinates")
            else:
                print(f"{h['pickup']} -> {h['delivery']} ({h['equipment']}): {h['loads']} loads, {h['first']} to {h['last']}")
                print(f"  median {money(h['median_rate'])} ({money(h['median_per_mile'])}/mi), "
                      f"10-90%: {money(h['p10_rate'])} - {money(h['p90_rate'])}")
                print(f"  equipment: {h['by_equipment']}")
                print(pd.DataFrame(h["monthly"]).to_string(index=False))
        elif args.cmd == "lanes":
            print(engine.busiest_lanes(args.top).to_string(index=False))
        elif args.cmd == "cities":
            print("\n".join(engine.search_cities(args.query, args.limit)) or "no match")
        elif args.cmd == "market":
            print(engine.market_trend(args.days).to_string())
            print(f"\nmarket elasticity {engine.model.beta:.3f}: a {args.what_if:+g}% market move changes rates by "
                  f"{engine.market_sensitivity(args.what_if):+.2f}%")
        elif args.cmd == "drift":
            print(engine.drift_report(read_table(args.csv)).to_string(index=False))
            print("\nPSI: < 0.1 stable, 0.1-0.25 watch, > 0.25 shifted (consider retraining)")
        elif args.cmd == "serve":
            from .web import serve

            serve(engine, args.host, args.port)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
