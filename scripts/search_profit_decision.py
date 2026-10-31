#!/usr/bin/env python3
"""Twelve-setting chronological profit search; never loads 2024+ panels."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from factor_repair.data_provider import DataProvider, file_record
from factor_repair.methods import profit_decision as method
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/profit_decision/development")
    parser.add_argument("--only", nargs="*", help="Resume a subset of the fixed twelve settings")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def main():
    args = parse_args()
    dest = args.output.resolve()
    if not dest.is_relative_to((ROOT / "runs/profit_decision").resolve()):
        raise ValueError("All outputs must remain under runs/profit_decision")
    dest.mkdir(parents=True, exist_ok=True)
    grid = method.settings_grid()
    if len(grid) > 12:
        raise ValueError("Initial candidate-setting budget exceeded")
    if args.only and not set(args.only) <= {p["name"] for p in grid}:
        raise ValueError("Unknown preregistered setting")
    registration = dict(settings=grid, market="nasdaq100", factors="all 41",
        fit_start="2019-01-01", development=["2022-01-01", "2023-12-31"],
        origins=[str(p.start_time.date()) for p in pd.period_range("2022Q1", "2023Q4", freq="Q")],
        objective="maximum compounded net return of once-continuously-executed stitched OOS predictions",
        fit_objective="sum log(1 + after-cost daily return), never permutation or label IC",
        timing="fit only whole execution dates whose label_end is strictly before origin",
        representation="original six coefficient slots and inputs; z+.25*tanh(theta dot [l,v,z*l,z*v,z*q,l*v])",
        cpu_threads=2, seed=args.seed)
    (dest / "registration.json").write_text(json.dumps(registration, indent=2) + "\n")
    provider = DataProvider(ROOT)
    data = provider.load("nasdaq100", start="2019-01-01", end="2023-12-31")
    if data.observations.date.max() >= pd.Timestamp("2024-01-01"):
        raise ValueError("Development data crossed its frozen date boundary")
    factors = list(data.factors)
    directions_path = ROOT / "runs/unified_six_markets/factor_directions.json"
    directions = json.loads(directions_path.read_text())["directions"]
    settings = ExecutionSettings.from_plan(provider.plan, data.market)
    data.provenance["execution_settings"] = asdict(settings)
    source_files = [Path(method.__file__), Path(__file__),
        ROOT / "src/factor_repair/data_provider.py", ROOT / "src/factor_repair/signal_evaluation.py",
        ROOT / "src/factor_repair/execution.py", directions_path]
    provenance = dict(data=data.provenance, execution=asdict(settings),
                      sources=[file_record(p, ROOT) for p in source_files])
    (dest / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    source_hash = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    periods = pd.period_range("2022Q1", "2023Q4", freq="Q")
    all_summary = []
    for params in grid:
        name = params["name"]
        folder = dest / "settings" / name
        folder.mkdir(parents=True, exist_ok=True)
        completion = folder / "completion.json"
        expected = dict(source_hash=source_hash, params=params, seed=args.seed)
        if completion.exists() and json.loads(completion.read_text()).get("inputs") == expected:
            all_summary.append(json.loads(completion.read_text())["summary"])
            continue
        if args.only and name not in args.only:
            continue
        tables, fits = [], []
        started = time.monotonic()
        for quarter in periods:
            cutoff = quarter.start_time
            model_path = folder / str(quarter) / "model.json"
            fit_inputs_path = model_path.parent / "fit_inputs.json"
            fit_inputs = dict(expected, cutoff=str(cutoff.date()))
            if (model_path.exists() and fit_inputs_path.exists()
                    and json.loads(fit_inputs_path.read_text()) == fit_inputs):
                model = json.loads(model_path.read_text())
                if model.get("params") != params:
                    raise ValueError("Existing fold model has different parameters")
            else:
                fit_params = dict(params, cache=str(dest / "cache"))
                model = method.fit(data, cutoff=cutoff, factors=factors, directions=directions,
                    params=fit_params, output=model_path.parent, seed=args.seed)
                fit_inputs_path.write_text(json.dumps(fit_inputs, indent=2) + "\n")
            current = data.observations[data.observations.date.between(cutoff, quarter.end_time)]
            tables.append(method.predict(model, current, factors=factors, directions=directions))
            fits.append(dict(quarter=str(quarter), **model))
            print(f"{name} {quarter}: theta={np.round(model['theta'], 3).tolist()}; "
                  f"elapsed={time.monotonic()-started:.1f}s", flush=True)
        table = pd.concat(tables, ignore_index=True)
        mask = data.execution.date.isin(table.date.unique())
        evaluation = evaluate_signals(data.execution.loc[mask].reset_index(drop=True),
            {name: table}, settings,
            outcomes=data.outcomes[data.outcomes.date.isin(table.date.unique())].reset_index(drop=True),
            settled_through="2023-12-31", prediction_diagnostics=False,
            include_signal_accounts=True)
        daily = evaluation.daily
        logs = np.log1p(daily.net_return.to_numpy(float))
        summary = dict(setting=name, net_total_return=float(np.expm1(logs.sum())),
            net_log_return=float(logs.sum()), cost_sum=float(daily.cost.sum()),
            turnover_sum=float(daily.turnover.sum()), dates=len(daily),
            max_active_coefficients=max(f["active_coefficients"] for f in fits),
            coefficient_slots=6, amplitude=method.AMPLITUDE,
            seconds=time.monotonic()-started)
        daily.to_csv(folder / "oos_daily.csv", index=False)
        evaluation.performance.to_csv(folder / "oos_performance.csv", index=False)
        evaluation.signal_performance.to_csv(folder / "oos_factor_performance.csv", index=False)
        pd.DataFrame([dict(quarter=f["cutoff"], selected=f["selected"],
            active_coefficients=f["active_coefficients"], fitting_start=f["fitting_start"],
            fitting_end=f["fitting_end"], **{"theta"+str(i): t for i,t in enumerate(f["theta"])})
            for f in fits]).to_csv(folder / "oos_fits.csv", index=False)
        completion.write_text(json.dumps(dict(inputs=expected, summary=summary), indent=2) + "\n")
        all_summary.append(summary)
        pd.DataFrame(all_summary).sort_values("net_total_return", ascending=False).to_csv(
            dest / "development_comparison.csv", index=False)
        print(f"Complete {name}: compounded net return {summary['net_total_return']:.6f}", flush=True)
    if len(all_summary) == len(grid):
        # Identity can win. The original causal control is also an eligible family.
        selected = max(all_summary, key=lambda r: (r["net_total_return"],
            -next(i for i,p in enumerate(grid) if p["name"] == r["setting"])))
        params = next(p for p in grid if p["name"] == selected["setting"])
        (dest / "selected_config.json").write_text(json.dumps(dict(params=params,
            selected_on="stitched chronological 2022--2023 net compounded return",
            development_summary=selected, candidate_settings=len(grid),
            final_api="fit(history, cutoff=quarter_origin, factors=all41, directions=frozen, params=params)",
            no_2024_or_later_data_loaded=True), indent=2) + "\n")
        final = method.fit(data, cutoff="2024-01-01", factors=factors, directions=directions,
            params=dict(params, cache=str(dest / "cache")), output=dest / "final_refit", seed=args.seed)
        print(json.dumps(dict(selected=params, final_theta=final["theta"])), flush=True)


if __name__ == "__main__":
    main()
