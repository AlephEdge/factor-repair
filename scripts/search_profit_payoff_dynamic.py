"""Freeze three causal recent-selection rules using Nasdaq100 2022--2023."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from factor_repair.data_provider import DataProvider
from factor_repair.methods import profit_payoff_dynamic as method
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals


def compound(values):
    return float(np.expm1(np.log1p(np.asarray(values, float)).sum()))


def prior(data, cutoff):
    return replace(data,
        observations=data.observations[data.observations.date < cutoff].copy(),
        outcomes=data.outcomes[data.outcomes.date < cutoff].copy(),
        execution=data.execution[data.execution.date < cutoff].copy())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"runs/profit_payoff_dynamic")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    provider = DataProvider(ROOT)
    factors = list(provider.factors)
    if len(factors) != 41:
        raise ValueError("Require the common 41 factors")
    direction_path = ROOT/"runs/unified_six_markets/factor_directions.json"
    directions = json.loads(direction_path.read_text())["directions"]
    data = provider.load("nasdaq100", start="2019-01-01", end="2023-12-31", features=[])
    execution = ExecutionSettings.from_plan(provider.plan, "nasdaq100")
    data.provenance["execution_settings"] = asdict(execution)
    hashes = method.source_hashes(ROOT)
    hashes["directions_file"] = hashlib.sha256(direction_path.read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(dict(source_hashes=hashes,
        data=data.provenance, candidates=[asdict(s) for s in method.CANDIDATES]), sort_keys=True).encode()).hexdigest()
    (args.output/"provenance.json").write_text(json.dumps(dict(fingerprint=fingerprint,
        source_hashes=hashes, data=data.provenance, execution=asdict(execution),
        development_only=True, selection_market="nasdaq100"), indent=2))
    pieces = {s.key: [] for s in method.CANDIDATES}
    fixed_pieces = {s.key: [] for s in method.FAMILIES}
    shape_cache, choices, audits = {}, [], []
    started = time.monotonic()
    for quarter in pd.period_range("2022Q1", "2023Q4", freq="Q"):
        cutoff = quarter.start_time
        history = prior(data, cutoff)
        sleeves, audit = method.prior_oof_accounts(history, cutoff,
            factors=factors, directions=directions, seed=args.seed, shape_cache=shape_cache)
        audits.extend([dict(outer_origin=str(cutoff.date()), **row) for row in audit])
        observation = data.observations[(data.observations.date >= cutoff) &
                                       (data.observations.date <= quarter.end_time)]
        cache_key = str(cutoff)
        bank = method._shape_bank(history, cutoff, factors, directions, args.seed)
        shape_cache[cache_key] = bank
        for name, prediction in method._bank_predictions(bank, observation, factors, directions).items():
            fixed_pieces[name].append(prediction)
        for setting in method.CANDIDATES:
            selected, records = method.select_settings(sleeves, cutoff, factors=factors, settings=setting)
            model = method._refit(history, cutoff, factors, directions, selected, setting,
                                 records, audit, args.seed, bank=bank)
            pieces[setting.key].append(method.predict(model, observation, factors=factors, directions=directions))
            choices.extend([dict(rule=setting.key, quarter=str(quarter), **row) for row in records])
        print(json.dumps(dict(quarter=str(quarter), elapsed_seconds=round(time.monotonic()-started, 1))), flush=True)
    ends = data.outcomes.groupby("date").label_end.max()
    allowed = ends[(ends < pd.Timestamp("2024-01-01")) & (ends.index >= pd.Timestamp("2022-01-01"))].index
    panel = data.execution[data.execution.date.isin(allowed)]
    signals = {name: pd.concat(part, ignore_index=True) for name, part in {**pieces, **fixed_pieces}.items()}
    signals = {name: table[table.date.isin(allowed)] for name, table in signals.items()}
    evaluation = evaluate_signals(panel, signals, execution, prediction_diagnostics=False,
                                  include_signal_accounts=True)
    evaluation.daily.to_csv(args.output/"validation_daily.csv", index=False)
    evaluation.performance.to_csv(args.output/"validation_performance.csv", index=False)
    pd.DataFrame(choices).to_csv(args.output/"quarterly_choices.csv", index=False)
    (args.output/"inner_audit.json").write_text(json.dumps(audits, indent=2))
    rows = []
    for (name, year), part in evaluation.daily.assign(year=evaluation.daily.date.dt.year).groupby(["method", "year"]):
        rows.append(dict(method=name, period=str(year), net_compounded_return=compound(part.net_return),
            cost=float(part.cost.sum()), mean_daily_turnover=float(part.turnover.mean())))
    for name, part in evaluation.daily.groupby("method"):
        rows.append(dict(method=name, period="2022-2023", net_compounded_return=compound(part.net_return),
            cost=float(part.cost.sum()), mean_daily_turnover=float(part.turnover.mean())))
    comparison = pd.DataFrame(rows)
    comparison.to_csv(args.output/"validation_comparison.csv", index=False)
    outer = comparison[(comparison.period == "2022-2023") & comparison.method.isin(pieces)]
    winner = outer.sort_values("net_compounded_return", ascending=False).iloc[0]
    setting = next(s for s in method.CANDIDATES if s.key == winner.method)
    first = comparison[(comparison.period == "2022") & comparison.method.isin(pieces)].sort_values("net_compounded_return", ascending=False).iloc[0]
    meta = comparison[(comparison.period == "2023") & (comparison.method == first.method)].iloc[0]
    identity = comparison[comparison.method == method.source.IDENTITY.key].set_index("period")
    payload = dict(method="factor_repair.methods.profit_payoff_dynamic", parameters=asdict(setting),
        selected_rule=setting.key, selection_period="2022-2023", selection_market="nasdaq100",
        net_compounded_return=float(winner.net_compounded_return),
        identity_net_compounded_return=float(identity.loc["2022-2023", "net_compounded_return"]),
        meta_check=dict(choose_outer_rule="2022", test="2023", selected_rule=first.method,
            net_compounded_return=float(meta.net_compounded_return),
            identity_net_compounded_return=float(identity.loc["2023", "net_compounded_return"])),
        source_hashes=hashes, fingerprint=fingerprint, execution=asdict(execution),
        max_bounded_correction=1., unit_original_coefficient=1.,
        caution="Outer rule selected on development returns; no 2024+ or transfer results consulted",
        account_continuity="Final selected signals traded as continuous 41 accounts across all eight quarters")
    (args.output/"selection.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
