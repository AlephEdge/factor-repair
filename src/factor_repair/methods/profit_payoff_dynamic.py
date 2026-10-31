"""Recent causal OOF selection of bounded own-factor payoff calibrations.

At each quarterly origin, nine existing own-factor alternatives are compared
using genuinely prior quarterly-refit trading accounts. Only settled prior
execution dates enter selection. The chosen map is then fitted at the origin.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from factor_repair.methods import profit_payoff as source
from factor_repair.signal_evaluation import ExecutionSettings, evaluate_signals

KEYS = source.KEYS
FAMILIES = (source.IDENTITY,) + source.CANDIDATES


@dataclass(frozen=True)
class Settings:
    lookback_quarters: int = 4
    uncertainty_penalty: float = 0.

    def __post_init__(self):
        if (self.lookback_quarters, self.uncertainty_penalty) not in ((2, 0.), (4, 0.), (4, 1.)):
            raise ValueError("Only the three frozen recent-selection rules are allowed")

    @property
    def key(self):
        return f"recent_q{self.lookback_quarters}_p{self.uncertainty_penalty:g}"


CANDIDATES = (Settings(2, 0.), Settings(4, 0.), Settings(4, 1.))


def _execution(history):
    supplied = history.provenance.get("execution_settings")
    if supplied is None:
        raise ValueError("Supply common execution_settings in training provenance")
    return supplied if isinstance(supplied, ExecutionSettings) else ExecutionSettings(**supplied)


def _shape_bank(history, cutoff, factors, directions, seed):
    """Four shape fits serve the existing amplitude alternatives exactly."""
    return {(target, months): source.fit_shape(history, cutoff, factors=factors,
        directions=directions, settings=source.Settings(target, months, 1.), seed=seed)
        for target in ("return", "rank") for months in (12, 24)}


def _bank_predictions(bank, observations, factors, directions):
    output = {}
    for setting in FAMILIES:
        if not setting.amplitude:
            table = observations[KEYS].copy()
            for factor in factors:
                table[factor] = np.where(observations.eligible,
                    observations[factor].to_numpy(float) * directions[factor], 0.)
        else:
            model = bank[(setting.target, setting.months)]
            # Prediction is pure. A shallow object replacement avoids mutation
            # of the shared family bank while changing only frozen amplitude.
            from dataclasses import replace
            table = source.predict(replace(model, settings=setting), observations,
                                   factors=factors, directions=directions)
        output[setting.key] = table
    return output


def prior_oof_accounts(history, cutoff, *, factors, directions, seed=7, shape_cache=None):
    """Four prior quarters of later executed predictions from earlier fits.

    All candidate accounts start from the same cash at the first quarter and
    carry holdings across quarter boundaries. Shorter selectors use the final
    two quarters of these same paths, retaining two quarters of account warmup.
    The optional cache stores only shape fits keyed by their true fit origin.
    """
    factors = source._validate(factors, directions)
    cutoff = pd.Timestamp(cutoff)
    period = cutoff.to_period("Q")
    start = (period - 4).start_time
    if start < pd.Timestamp("2020-01-01"):
        raise ValueError("Recent selection requires four OOF quarters after 2019 warmup")
    ends = history.outcomes.groupby("date").label_end.max()
    allowed = ends[(ends.index >= start) & (ends.index < cutoff) & (ends < cutoff)].index
    panel = history.execution[history.execution.date.isin(allowed)]
    if panel.empty:
        raise ValueError("No settled prior OOF execution dates")
    pieces = {setting.key: [] for setting in FAMILIES}
    audit = []
    for quarter in pd.period_range(start, (period - 1).end_time, freq="Q"):
        origin = quarter.start_time
        observations = history.observations.loc[history.observations.date.isin(allowed) &
            (history.observations.date >= origin) & (history.observations.date <= quarter.end_time)]
        if observations.empty:
            continue
        cache_key = str(origin)
        if shape_cache is not None and cache_key in shape_cache:
            bank = shape_cache[cache_key]
        else:
            bank = _shape_bank(history, origin, factors, directions, seed)
            if shape_cache is not None:
                shape_cache[cache_key] = bank
        for name, prediction in _bank_predictions(bank, observations, factors, directions).items():
            pieces[name].append(prediction)
        training = history.supervised(origin)
        audit.append(dict(origin=str(origin.date()),
            latest_training_label_end=str(training.label_end.max()),
            validation_start=str(observations.date.min().date()),
            validation_end=str(observations.date.max().date())))
    signals = {name: pd.concat(part, ignore_index=True) for name, part in pieces.items()}
    evaluated = evaluate_signals(panel, signals, _execution(history),
        prediction_diagnostics=False, include_signal_accounts=True)
    return evaluated.signal_daily, audit


def select_settings(sleeves, cutoff, *, factors, settings):
    """Choose positive recent excess log wealth, optionally uncertainty shrunk."""
    cutoff = pd.Timestamp(cutoff)
    start = (cutoff.to_period("Q") - settings.lookback_quarters).start_time
    recent = sleeves[(sleeves.date >= start) & (sleeves.date < cutoff)]
    selected, records = {}, []
    for factor in factors:
        table = recent[recent.signal == factor].pivot(index="date", columns="method", values="net_return")
        if table.empty or not np.isfinite(table.to_numpy()).all():
            raise ValueError("Incomplete prior OOF candidate accounts")
        baseline = np.log1p(table[source.IDENTITY.key])
        choice, best = source.IDENTITY, 0.
        quarter_count = table.index.to_period("Q").nunique()
        for candidate in source.CANDIDATES:
            excess = np.log1p(table[candidate.key]) - baseline
            quarters = excess.groupby(excess.index.to_period("Q")).sum()
            score = float(quarters.mean())
            if settings.uncertainty_penalty:
                uncertainty = float(quarters.std(ddof=1)/np.sqrt(len(quarters))) if len(quarters) > 1 else np.inf
                score -= settings.uncertainty_penalty * uncertainty
            if score > best + 1e-12:
                choice, best = candidate, score
        selected[factor] = choice
        records.append(dict(factor=factor, setting=choice.key, score=best,
                            selection_quarters=quarter_count))
    return selected, records


def _refit(history, cutoff, factors, directions, selected, settings, records, audit, seed, bank=None):
    corrections = {}
    for target, months in sorted({(s.target, s.months) for s in selected.values() if s.amplitude}):
        group = [f for f in factors if selected[f].amplitude and
                 (selected[f].target, selected[f].months) == (target, months)]
        local = (bank[(target, months)] if bank is not None else
            source.fit_shape(history, cutoff, factors=group, directions=directions,
                settings=source.Settings(target, months, 1.), seed=seed))
        corrections.update({f: local.corrections[f] for f in group})
    corrections.update({f: tuple(np.zeros(len(source.KNOTS))) for f in factors if not selected[f].amplitude})
    model = source.PayoffModel(corrections, {f: directions[f] for f in factors}, source.IDENTITY,
        str(pd.Timestamp(cutoff)), asdict(_execution(history)), {}, int(seed), selected)
    model.selection = dict(objective="recent prior OOF after-cost compounded sleeve return",
        parameters=asdict(settings), chosen_per_factor={f: asdict(v) for f, v in selected.items()},
        choices=records, inner_origins=audit, unit_original_coefficient=1., max_bounded_correction=1.,
        validation_settlement="label_end strictly earlier than current origin",
        candidate_accounts="continuous through four prior quarters; short rule scores final two")
    return model


def fit(history, *, cutoff, factors, directions, params, output=None, seed=7):
    factors = source._validate(factors, directions)
    cutoff = pd.Timestamp(cutoff)
    settings = params if isinstance(params, Settings) else Settings(**params)
    if history.observations.empty or history.observations.date.min() < pd.Timestamp("2019-01-01"):
        raise ValueError("Training history must begin in or after 2019")
    if (history.observations.date >= cutoff).any():
        raise ValueError("History observations must strictly precede cutoff")
    if cutoff != cutoff.to_period("Q").start_time:
        raise ValueError("Dynamic selection requires a quarterly origin")
    _execution(history)
    sleeves, audit = prior_oof_accounts(history, cutoff, factors=factors,
                                       directions=directions, seed=seed)
    selected, records = select_settings(sleeves, cutoff, factors=factors, settings=settings)
    model = _refit(history, cutoff, factors, directions, selected, settings, records, audit, seed)
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output/"selection.json").write_text(json.dumps(model.selection, indent=2))
        with (output/"model.pkl").open("wb") as stream:
            pickle.dump(model, stream)
    return model


def predict(model, observations, *, factors, directions, history=None):
    return source.predict(model, observations, factors=factors, directions=directions, history=history)


def source_hashes(root):
    paths = ["src/factor_repair/methods/profit_payoff_dynamic.py",
             "src/factor_repair/methods/profit_payoff.py",
             "src/factor_repair/data_provider.py", "src/factor_repair/signal_evaluation.py",
             "src/factor_repair/execution.py", "scripts/search_profit_payoff_dynamic.py",
             "tests/test_profit_payoff_dynamic.py"]
    return {name: hashlib.sha256((Path(root)/name).read_bytes()).hexdigest() for name in paths}
