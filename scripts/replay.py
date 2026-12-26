"""Replay all six policies with local panels and frozen shadow evidence."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from factor_repair.gating import load_gates
from factor_repair.replay import run_market


def main():
    plan = json.loads((ROOT / "configs/replay.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["all", *plan["markets"]], default="all")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "build/replay")
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Verify the frozen gate inputs without any security-level data",
    )
    args = parser.parse_args()
    if args.output.resolve().is_relative_to((ROOT / "results").resolve()):
        parser.error("Choose a replay output directory outside results/")
    markets = plan["markets"] if args.market == "all" else [args.market]
    for market in markets:
        folder = ROOT / "inputs" / market
        if args.check_inputs:
            dates, choices, _ = load_gates(folder, plan["markets"][market])
            print(
                f"{market}: verified {len(choices)} decisions over {len(dates)} sessions"
            )
            continue
        try:
            result = run_market(plan, market, folder, args.data_root)
        except FileNotFoundError as e:
            parser.error(f"{e}. See docs/replay.md for the local data layout.")
        args.output.mkdir(parents=True, exist_ok=True)
        path = args.output / f"{market}.csv"
        result.to_csv(path, index=False)
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
