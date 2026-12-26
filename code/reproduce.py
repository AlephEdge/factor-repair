"""Reproduce Factor Repair from the paper records or replay the six policies on local panels."""

import argparse
import json
from pathlib import Path

from factor_repair.gating import load_gates
from factor_repair.replay import run_market
from factor_repair.results import export, main_tables

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def reproduce(plan, output):
    from factor_repair.controls import control_tables
    from factor_repair.figures import render
    from factor_repair.ranks import rank_tables
    from factor_repair.risk import risk_tables

    count = 0
    for market, spec in plan["markets"].items():
        _, decisions, _ = load_gates(DATA / "gates", market, spec)
        count += len(decisions)
    print(f"Checked {count} quarterly decisions across six indices.")
    tables, differences = main_tables(DATA)
    tables.update(control_tables(DATA))
    tables.update(risk_tables(DATA))
    tables.update(rank_tables(DATA))
    tables["table04_gating"] = render(DATA / "paper46", output / "figures")
    export(tables, output / "tables")
    export({"archive_difference": differences}, output)

    print("\nTable 2. Monthly gains over Original, July 2022 to April 2026")
    print(
        f"{'Rule':24} {'Rank correlation':>16} {'Gain (pp)':>12} {'Months ahead':>14}"
    )
    for row in tables["table02_monthly"]:
        print(
            f"{row['rule']:24} {row['mean_rho']:16.3f} {row['gain_pp']:+12.3f} {row['months_ahead']:11}/46"
        )
    print(f"\nSaved {len(tables)} numeric tables and six figures in {output}.")
    print("Table 17 reports archived order-size statistics. See code/README.md.")


def main():
    plan = json.loads((DATA / "replay.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "output", help="Output directory"
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        help="Run a separate stock-level replay with local panels and styles",
    )
    parser.add_argument(
        "--market",
        choices=["all", *plan["markets"]],
        help="Limit the stock-level replay to one index",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.is_relative_to(DATA.resolve()):
        parser.error("Choose an output directory outside code/data/")
    if args.data_root is None:
        if args.market:
            parser.error("--market requires --data-root")
        reproduce(plan, output)
        return

    markets = plan["markets"] if args.market in (None, "all") else [args.market]
    for market in markets:
        try:
            result, participation = run_market(
                plan, market, DATA / "gates", args.data_root
            )
        except FileNotFoundError as e:
            parser.error(f"{e}. See code/README.md for the local data layout.")
        path = output / "replay" / f"{market}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path, index=False)
        export({f"{market}_capacity": [participation]}, path.parent)
        print(f"Wrote {path} and the capacity estimates for {market}.")


if __name__ == "__main__":
    main()
