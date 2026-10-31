#!/usr/bin/env python3
"""Replay original factors and the four-condition B repair, without GP search."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.sources import save_json
from scripts.run_unified_study import (
    CANDIDATES, candidate_evidence, canonical_expression, choose_operations,
    compound, configuration, continuous_accounts, freeze_directions,
    input_fingerprint, load, account_performance,
)

POLICIES = ["original", "market_state"]
TABLES = ["performance", "quarterly", "daily", "factor_quarterly"]
CACHE_FILES = [
    "protocol.json", "candidate_history.csv", "base_operations.csv",
    "decisions.csv", *[f"{name}.csv" for name in TABLES],
]


def b_decisions(operations: pd.DataFrame, factors, market: str,
                country: str) -> pd.DataFrame:
    """Apply one transparent market-quarter choice to every original factor."""
    if operations.quarter.duplicated().any():
        raise ValueError(f"{market}: duplicate quarterly B choices")
    invalid = set(operations.candidate) - {"original", *CANDIDATES}
    if invalid:
        raise ValueError(f"{market}: unsupported B conditions: {sorted(invalid)}")
    rows = []
    for choice in operations.itertuples(index=False):
        for factor in factors:
            expression = (factor if choice.candidate == "original" else
                          canonical_expression(factor, choice.candidate, ""))
            rows.append({
                "country": country, "policy": "market_state", "market": market,
                "quarter": choice.quarter, "factor": factor,
                "candidate": choice.candidate, "expression": expression,
            })
    return pd.DataFrame(rows, columns=[
        "country", "policy", "market", "quarter", "factor", "candidate", "expression",
    ])


def directions_for_run(plan: dict, output: Path, factor_limit=None) -> dict:
    """Reuse the frozen 2018 directions; do not recalibrate a completed study."""
    path = output / "factor_directions.json"
    if not path.exists():
        return freeze_directions(plan, output, factor_limit)
    saved = json.loads(path.read_text())
    directions = saved["directions"]
    expected = set(configuration(plan, "sp500", factor_limit).factors)
    if set(directions) != expected:
        raise ValueError("Saved directions do not match the configured factor set")
    if any(value not in (-1, 1) for value in directions.values()):
        raise ValueError("Saved factor directions must be +1 or -1")
    if saved.get("source") != "sp500" or saved.get("period") != plan["direction_calibration"]:
        raise ValueError("Saved directions do not match the frozen S&P500 calibration")
    return directions


def complete_b_cache(dest: Path, fingerprint: str, factors) -> bool:
    """Accept complete original A/B replays without requiring any GP artifacts."""
    if not all((dest / name).is_file() for name in CACHE_FILES):
        return False
    try:
        protocol = json.loads((dest / "protocol.json").read_text())
        if (protocol.get("input_fingerprint") != fingerprint
                or not protocol.get("continuous_replay_verified")
                or set(protocol["config"]["factors"]) != set(factors)):
            return False
        tables = {name: pd.read_csv(dest / f"{name}.csv") for name in TABLES}
        if any(not set(POLICIES).issubset(table.policy.unique())
               for table in tables.values()):
            return False
        daily = tables["daily"]
        a_dates = set(daily.loc[daily.policy == "original", "date"])
        b_dates = set(daily.loc[daily.policy == "market_state", "date"])
        if not a_dates or a_dates != b_dates:
            return False
        quarters = set(pd.to_datetime(list(a_dates)).to_period("Q").astype(str))
        operations = pd.read_csv(dest / "base_operations.csv")
        decisions = pd.read_csv(dest / "decisions.csv")
        decisions = decisions[decisions.policy == "market_state"]
        expected = {(quarter, factor) for quarter in quarters for factor in factors}
        actual = set(zip(decisions.quarter, decisions.factor))
        if actual != expected or len(decisions) != len(expected):
            return False
        if set(operations.quarter) != quarters or operations.quarter.duplicated().any():
            return False
        for policy in POLICIES:
            selected = tables["factor_quarterly"].query("policy == @policy")
            if (set(zip(selected.quarter, selected.factor)) != expected
                    or len(selected) != len(expected)):
                return False
        return True
    except (KeyError, ValueError, OSError, pd.errors.ParserError):
        return False


def run_market(plan: dict, market: str, directions: dict, output: Path,
               smoke=False, resume=False) -> str:
    dest = output / market
    dest.mkdir(parents=True, exist_ok=True)
    cfg = configuration(plan, market, 1 if smoke else None)
    fingerprint = input_fingerprint(plan, market, directions)
    if resume and complete_b_cache(dest, fingerprint, cfg.factors):
        print(f"Already complete (A/B reused): {market}", flush=True)
        return "reused"

    print(f"Running B repair: {market}", flush=True)
    frame = load(plan, market, cfg)
    spec = plan["markets"][market]
    history_start = max("2019-01-01", spec["start"] if market == "star50" else "2019-01-01")
    history_frame = frame[
        frame.date.between(history_start, plan["end"])
        & (frame.label_end <= pd.Timestamp(plan["end"]))
    ].reset_index(drop=True)
    if smoke:
        history_frame = history_frame[
            history_frame.date < pd.Timestamp(spec["start"]) + pd.DateOffset(months=12)
        ].reset_index(drop=True)
    evaluator = Evaluator(Panel(history_frame, {"continuous": history_frame}, {}, {}), cfg)
    evaluator.set_factor_directions(directions)
    history = candidate_evidence(history_frame, cfg, evaluator.env("continuous"), dest)
    operations = choose_operations(history, str(pd.Period(spec["start"], freq="Q")))
    operations.to_csv(dest / "base_operations.csv", index=False)
    country = "china" if spec["country"] == "cn" else "us"
    decisions = b_decisions(operations, cfg.factors, market, country)
    decisions.to_csv(dest / "decisions.csv", index=False)
    online_frame = history_frame[history_frame.date >= pd.Timestamp(spec["start"])].reset_index(drop=True)
    daily, factor_quarterly = continuous_accounts(
        online_frame, cfg, directions, decisions, market, POLICIES,
    )
    daily["country"] = country
    daily["quarter"] = pd.to_datetime(daily.date).dt.to_period("Q").astype(str)
    daily.to_csv(dest / "daily.csv", index=False)
    factor_quarterly.to_csv(dest / "factor_quarterly.csv", index=False)
    performance = pd.DataFrame([
        {"market": market, "policy": policy, **account_performance(part.sort_values("date"))}
        for policy, part in daily.groupby("policy")
    ])
    performance.to_csv(dest / "performance.csv", index=False)
    quarterly = daily.groupby(["market", "policy", "quarter"], as_index=False).agg(
        return_=("net_return", compound),
    )
    original = quarterly[quarterly.policy == "original"][["quarter", "return_"]].rename(
        columns={"return_": "original_return"},
    )
    quarterly = quarterly.merge(original, on="quarter")
    quarterly["gain"] = quarterly.return_ - quarterly.original_return
    quarterly["partial_quarter"] = quarterly.quarter.isin(
        ["2026Q2"] + (["2020Q3"] if market == "star50" else []),
    )
    quarterly.to_csv(dest / "quarterly.csv", index=False)
    quality = json.loads((ROOT / plan["data_root"] / "panels" / market / "quality.json").read_text())
    save_json(dest / "protocol.json", {
        "status": "smoke" if smoke else "completed_with_data_limitations",
        "input_fingerprint": fingerprint, "market": market,
        "plan": plan, "config": asdict(cfg), "quality": quality,
        "base_selection_unit": "one market, all factor sleeves equally weighted",
        "direction_source": "sp500 2018, frozen before 2020 for every market",
        "continuous_replay_verified": True,
        "continuous_replay_method": "continuous_accounts; holdings and cash persist across quarters",
        "b_method": {
            "expression": "A * (1 + 0.5 * C0)", "condition_values": [0, 1],
            "conditions": list(CANDIDATES), "selection": "last_two_completed_quarters",
            "fallback": "original when no strictly positive mean improvement",
            "entrypoint": "scripts/run_b_study.py",
        },
        "source_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    print(performance.to_string(index=False), flush=True)
    return "computed"


def aggregate_results(output: Path, markets) -> None:
    for name in TABLES:
        tables = []
        for market in markets:
            table = pd.read_csv(output / market / f"{name}.csv")
            tables.append(table[table.policy.isin(POLICIES)])
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(output / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/unified_benchmark.json")
    parser.add_argument("--markets", nargs="+")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true", help="reuse matching complete A/B accounts")
    args = parser.parse_args()
    plan_path = ROOT / args.plan
    plan = json.loads(plan_path.read_text())
    markets = args.markets or list(plan["markets"])
    invalid = set(markets) - set(plan["markets"])
    if invalid:
        parser.error(f"Unknown markets: {', '.join(sorted(invalid))}")
    if args.check:
        missing = []
        for market in markets:
            path = ROOT / plan["data_root"] / "panels" / market
            ready = (path / "quality.json").is_file() and bool(list(path.glob("panel-*.parquet")))
            print(market, "ready" if ready else "missing panel")
            if not ready:
                missing.append(market)
        if missing:
            raise SystemExit(1)
        return
    output = ROOT / "runs" / ("unified_six_markets_smoke" if args.smoke else "unified_six_markets")
    output.mkdir(parents=True, exist_ok=True)
    directions = directions_for_run(plan, output, 1 if args.smoke else None)
    for market in markets:
        run_market(plan, market, directions, output, args.smoke, args.resume)
    completed = [market for market in plan["markets"] if complete_b_cache(
        output / market, input_fingerprint(plan, market, directions), directions,
    )]
    aggregate_results(output, completed)
    save_json(output / "manifest.json", {
        "requested_markets": list(plan["markets"]), "completed_markets": completed,
        "missing_markets": sorted(set(plan["markets"]) - set(completed)),
        "status": "smoke" if args.smoke else (
            "all_replays_finished" if len(completed) == len(plan["markets"]) else "partial"
        ),
        "policies": POLICIES, "entrypoint": "scripts/run_b_study.py",
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    main()
