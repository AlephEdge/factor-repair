"""Frozen three-configuration own-factor calibration development experiment."""
from __future__ import annotations
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

from factor_repair.data_provider import DataProvider, ResearchData
from factor_repair.methods.profit_exact_payoff import FAMILIES, fit, model_for_family, predict
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs/profit_exact_payoff"


def prior_clone(data, cutoff, settings):
    ends = data.outcomes.groupby("date").label_end.max()
    dates = ends[(ends.index < cutoff) & (ends < cutoff)].index
    return ResearchData(data.market,
        data.observations[data.observations.date.isin(dates)].copy(deep=True),
        data.outcomes[data.outcomes.date.isin(dates)].copy(deep=True),
        data.execution[data.execution.date.isin(dates)].copy(deep=True),
        dict(data.factors), {}, {"execution_settings": asdict(settings)})


def main():
    started = time.monotonic()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    provider = DataProvider(ROOT)
    factors = list(provider.factors)
    directions = json.loads((ROOT / "runs/unified_six_markets/factor_directions.json").read_text())["directions"]
    if len(factors) != 41:
        raise ValueError("Expected all 41 factors")
    settings = ExecutionSettings.from_plan(provider.plan, "nasdaq100")
    data = provider.load("nasdaq100", start="2019-01-01", end="2023-12-31", factors=factors, features=[])
    pieces = {name: [] for name in FAMILIES}
    causal = []
    choices = []
    for period in pd.period_range("2022Q1", "2023Q4", freq="Q"):
        cutoff = period.start_time
        history = prior_clone(data, cutoff, settings)
        model = fit(history, cutoff=cutoff, factors=factors, directions=directions,
            params={"family": "dual"}, output=OUTPUT / "models" / str(period), seed=7)
        observation = data.observations[data.observations.date.dt.to_period("Q") == period].copy()
        causal.append({**model.causal, "quarter": str(period),
            "predicted_start": str(observation.date.min()), "predicted_end": str(observation.date.max()),
            "prior_clone": True})
        for family in FAMILIES:
            selected = model_for_family(model, family)
            pieces[family].append(predict(selected, observation, factors=factors, directions=directions))
            for factor in factors:
                choices.append({"quarter": str(period), "family": family, "factor": factor,
                    "map": selected.choices[factor], **model.candidate_returns[factor]})
        print(json.dumps({"quarter": str(period), "elapsed_seconds": round(time.monotonic()-started, 2)}), flush=True)
        if time.monotonic()-started > 440:
            raise RuntimeError("Fixed development budget exhausted")
    signals = {family: pd.concat(frames, ignore_index=True) for family, frames in pieces.items()}
    ends = data.outcomes.groupby("date").label_end.max()
    allowed_dates = ends[(ends.index >= pd.Timestamp("2022-01-01")) &
                         (ends < pd.Timestamp("2024-01-01"))].index
    execution = data.execution[data.execution.date.isin(allowed_dates)].copy()
    signals = {name: table[table.date.isin(allowed_dates)].copy()
               for name, table in signals.items()}
    result = evaluate_signals(execution, signals, settings, prediction_diagnostics=False,
        include_signal_accounts=True)
    result.daily.to_parquet(OUTPUT / "daily.parquet", index=False)
    result.signal_daily[["date", "method", "signal", "net_return", "cost", "turnover"]].to_parquet(
        OUTPUT / "factor_daily.parquet", index=False)
    result.performance.to_csv(OUTPUT / "performance.csv", index=False)
    result.signal_performance.to_csv(OUTPUT / "factor_performance.csv", index=False)
    pd.DataFrame(choices).to_csv(OUTPUT / "quarterly_choices.csv", index=False)
    by_name = result.performance.set_index("method")
    selected = by_name.net_total_return.idxmax()
    identity = float(by_name.loc["identity", "net_total_return"])
    best = float(by_name.loc[selected, "net_total_return"])
    sources = ["src/factor_repair/methods/profit_exact_payoff.py", "scripts/search_profit_exact_payoff.py",
        "tests/test_profit_exact_payoff.py", "src/factor_repair/methods/exploratory_c.py",
        "src/factor_repair/data_provider.py", "src/factor_repair/signal_evaluation.py",
        "src/factor_repair/execution.py", "src/factor_repair/evaluation.py",
        "runs/unified_six_markets/factor_directions.json"]
    hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    summary = {"experiment": "finite exact own-factor upper-tail calibration", "frozen": True,
        "outer_configurations": list(FAMILIES), "selected_family": selected,
        "identity_net_total_return": identity, "selected_net_total_return": best,
        "selected_gain": best-identity, "performance": result.performance.to_dict("records"),
        "development_market": "nasdaq100", "data_start": "2019-01-01", "data_end": "2023-12-31",
        "predicted_quarters": [str(x) for x in pd.period_range("2022Q1", "2023Q4", freq="Q")],
        "selection_metric": "common evaluator after-cost net compound return",
        "continuous_execution": True, "factors": factors, "directions": directions,
        "execution_settings": asdict(settings), "causal_records": causal,
        "evaluation_protocol": result.protocol,
        "source_hashes": hashes, "data_provenance": data.provenance,
        "elapsed_seconds": time.monotonic()-started, "cpu_threads": 2,
        "heldout_data_loaded": False,
        "limitations": "Development selection only; no heldout inference and no claim of causal alpha."}
    (OUTPUT / "selection.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"selected_family": selected, "identity": identity, "selected": best,
        "gain": best-identity, "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
