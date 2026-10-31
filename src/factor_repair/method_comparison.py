"""Coordinate data, independent methods and one common signal evaluator."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .data_provider import DataProvider, ResearchData, file_record
from .signal_evaluation import ExecutionSettings, evaluate_signals

METHODS = ['condition', 'error_correction', 'measurement_recovery', 'learned_repair', 'decision_focused']


def method_module(plan, name):
    """Resolve an explicitly declared method implementation, preserving the baseline."""
    return importlib.import_module(plan.get('method_modules', {}).get(
        name, f'factor_repair.methods.{name}'))


def subset(data, start, end):
    mask = data.observations.date.between(start, end)
    observations = data.observations.loc[mask].reset_index(drop=True)
    if observations.empty:
        raise ValueError('Empty requested data period')
    provenance = dict(data.provenance, actual_start=str(observations.date.min().date()),
                      actual_end=str(observations.date.max().date()), rows=len(observations))
    return ResearchData(data.market, observations,
        data.outcomes.loc[data.outcomes.date.between(start, end)].reset_index(drop=True),
        data.execution.loc[data.execution.date.between(start, end)].reset_index(drop=True),
        dict(data.factors), dict(data.features), provenance)


def permuted_observations(observations, factors, seed):
    """Use one shared stock permutation for all A channels, preserving their joint structure."""
    result = observations.copy()
    l, v = observations.liquidity.to_numpy(), observations.volatility.to_numpy()
    eligible = observations.eligible.to_numpy(bool)
    group = (l > 0).astype(int)*2+(v > 0)
    values = observations[factors].to_numpy(copy=True)
    for date, positions in observations.groupby('date', sort=True).indices.items():
        entropy = hashlib.sha256(f'{seed}|{date}'.encode()).digest()[:8]
        rng = np.random.default_rng(int.from_bytes(entropy, 'little'))
        for g in range(4):
            ix = np.asarray(positions)
            ix = ix[eligible[ix] & (group[ix] == g) & (l[ix] != 0) & (v[ix] != 0)]
            values[ix] = values[rng.permutation(ix)]
    result[factors] = values
    return result


def condition_signals(observations, factors, directions, operations):
    choices = operations.set_index('quarter').candidate
    quarters = observations.date.dt.to_period('Q').astype(str)
    multiplier = np.ones(len(observations))
    for quarter in quarters.unique():
        choice = str(choices.loc[quarter])
        if choice == 'original':
            continue
        feature, direction, soft = choice.split('_')
        if feature not in ('liquidity', 'volatility') or direction not in ('high', 'low') or soft != 'soft':
            raise ValueError(f'Unknown baseline condition: {choice}')
        active = observations[feature] > 0 if direction == 'high' else observations[feature] < 0
        multiplier[(quarters == quarter).to_numpy() & active.to_numpy()] = 1.5
    values = observations[factors].to_numpy()*np.array([directions[f] for f in factors])*multiplier[:, None]
    return score_table(observations, factors, values)


def score_table(observations, factors, values):
    return pd.concat([observations[['date', 'asset']].reset_index(drop=True),
        pd.DataFrame(np.asarray(values, dtype='float32'), columns=factors)], axis=1)


def native_signals(observations, factors, directions):
    return score_table(observations, factors,
        observations[factors].to_numpy()*np.array([directions[f] for f in factors]))


def prediction_summary(data, table, method):
    """Batch all factor ranks within each day; only settled, valid eligible labels."""
    columns = [c for c in table if c not in ('date', 'asset')]
    keys = pd.MultiIndex.from_frame(data.observations[['date', 'asset']])
    values = table.set_index(['date', 'asset']).reindex(keys)[columns].to_numpy(float)
    eligible = data.observations.eligible.to_numpy(bool)
    outcomes = data.outcomes.set_index(['date', 'asset'])
    if not outcomes.index.is_unique:
        raise ValueError('Duplicate prediction outcome keys')
    outcomes = outcomes.reindex(keys)
    if outcomes[['label_valid', 'target']].isna().any().any():
        raise ValueError('Prediction outcomes must cover every observation key')
    valid = outcomes.label_valid.to_numpy(bool) & eligible
    target = outcomes.target.to_numpy(float)
    daily = []
    for date, ix in data.observations.groupby('date', sort=True).indices.items():
        ix = np.asarray(ix)[valid[ix]]
        if len(ix) < 5:
            continue
        x = rankdata(values[ix], axis=0)
        y = rankdata(target[ix])
        x -= x.mean(axis=0); y -= y.mean()
        denominator = np.sqrt((x*x).sum(axis=0)*(y*y).sum())
        ic = np.divide((x*y[:, None]).sum(axis=0), denominator,
                       out=np.zeros(len(columns)), where=denominator > 1e-12)
        daily.append(ic)
    means = np.mean(daily, axis=0) if daily else np.zeros(len(columns))
    return pd.DataFrame(dict(market=data.market, method=method,
        signal=columns, rank_ic=means, dates=len(daily)))


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _sources(provider, root):
    files = ['src/factor_repair/data_provider.py', 'src/factor_repair/signal_evaluation.py',
             'src/factor_repair/method_comparison.py', 'src/factor_repair/execution.py',
             'src/factor_repair/evaluation.py']
    return [file_record(root/name, root) for name in files]


def fitted_models(provider, plan, output, directions, resume=True):
    root = provider.root
    data = provider.load(plan['training_market'], start=plan['train'][0], end=plan['validation'][1])
    train = subset(data, *plan['train']); validation = subset(data, *plan['validation'])
    settings = ExecutionSettings.from_plan(provider.plan, data.market)
    train.provenance['execution_settings'] = asdict(settings)
    validation.provenance['execution_settings'] = asdict(settings)
    factors = list(data.factors)
    models = {}
    for name in plan['methods']:
        if name == 'condition' and name not in plan.get('method_modules', {}):
            continue
        module = method_module(plan, name)
        dest = output/'models'/name
        dest.mkdir(parents=True, exist_ok=True)
        signature = dict(plan=plan, train=data.provenance, directions=directions,
            common_sources=_sources(provider, root), method_source=file_record(Path(module.__file__), root))
        original = root/f'src/factor_repair/methods/{name}.py'
        if original.exists() and original.resolve() != Path(module.__file__).resolve():
            signature['original_method_source'] = file_record(original, root)
        fingerprint = _signature(signature)
        record, checkpoint = dest/'protocol.json', dest/'model.pkl'
        if resume and record.exists() and checkpoint.exists() and json.loads(record.read_text())['fingerprint'] == fingerprint:
            print(f'Reusing fitted model: {name}', flush=True)
            with checkpoint.open('rb') as stream:
                model = pickle.load(stream)
        else:
            print(f'Fitting {name}', flush=True)
            started = time.monotonic()
            model = module.fit(train, validation, factors=factors, directions=directions,
                               output=dest, seed=plan['seed'])
            with checkpoint.open('wb') as stream:
                pickle.dump(model, stream)
            record.write_text(json.dumps(dict(fingerprint=fingerprint, inputs=signature,
                training_seconds=time.monotonic()-started), indent=2)+'\n')
        models[name] = (module, model)
    return models, factors


def run_market(provider, plan, market, models, factors, directions, output, resume=True):
    root = provider.root
    dest = output/'markets'/market
    dest.mkdir(parents=True, exist_ok=True)
    history = provider.load(market, start=plan['train'][0], end=plan['test'][1])
    data = subset(history, *plan['test'])
    # The execution returns and one-day labels share the same settlement time.
    settled = (data.outcomes.label_end <= pd.Timestamp(plan['test'][1])).groupby(data.outcomes.date).all()
    end = settled[settled].index.max()
    data = subset(data, plan['test'][0], end)
    settings = ExecutionSettings.from_plan(provider.plan, market)
    legacy_condition = 'condition' in plan['methods'] and 'condition' not in models
    operations_path = root/'runs/unified_six_markets'/market/'base_operations.csv'
    operations = pd.read_csv(operations_path) if legacy_condition else None
    signatures = dict(plan=plan, market=market, data=history.provenance,
        common_sources=_sources(provider, root),
        operations=file_record(operations_path, root) if legacy_condition else None,
        models={name: file_record(output/'models'/name/'model.pkl', root) for name in models},
        directions=directions, execution=asdict(settings))
    fingerprint = _signature(signatures)
    if resume and (dest/'protocol.json').exists():
        saved = json.loads((dest/'protocol.json').read_text())
        if saved['fingerprint'] == fingerprint and all((dest/file).exists() for file in saved['files']):
            if all(file_record(dest/file, root)['sha256'] == digest for file, digest in saved['files'].items()):
                print(f'Reusing complete comparison: {market}', flush=True)
                return
    shuffled = permuted_observations(data.observations, factors, plan['permutation_seed'])
    daily, metrics, predictions = [], [], []
    extra_files = []
    started = time.monotonic()
    def measure(name, real, permuted):
        expected = {'date', 'asset', *factors}
        if set(real) != expected or set(permuted) != expected:
            raise ValueError(f'{name}: common comparison requires the same complete factor outputs')
        print(f'Evaluating {market}: {name}', flush=True)
        result = evaluate_signals(data.execution,
            {name: real, 'permuted_'+name: permuted}, settings,
            outcomes=data.outcomes, settled_through=plan['test'][1], prediction_diagnostics=False)
        result.daily['market'] = market
        result.performance['market'] = market
        daily.append(result.daily); metrics.append(result.performance)
        predictions.append(prediction_summary(data, real, name))
        pd.concat(daily, ignore_index=True).to_csv(dest/'daily.partial.csv', index=False)
        print(f'Complete {market}: {name}; {time.monotonic()-started:.1f}s', flush=True)
    measure('original', native_signals(data.observations, factors, directions),
            native_signals(shuffled, factors, directions))
    for name in plan['methods']:
        if name == 'condition' and legacy_condition:
            real = condition_signals(data.observations, factors, directions, operations)
            permuted = condition_signals(shuffled, factors, directions, operations)
        else:
            module, model = models[name]
            real = module.predict(model, data.observations, factors=factors,
                directions=directions, history=history)
            permuted = module.predict(model, shuffled, factors=factors,
                directions=directions, history=history)
        measure(name, real, permuted)
        if name == 'measurement_recovery' and hasattr(module, 'recovery_diagnostics'):
            module.recovery_diagnostics(model, data.observations,
                factors=factors, directions=directions, split=market+'_test',
                seed=7001).to_csv(dest/'measurement_recovery_mse.csv', index=False)
            extra_files.append('measurement_recovery_mse.csv')
        del real, permuted
    tables = {'daily.csv': pd.concat(daily, ignore_index=True),
              'performance.csv': pd.concat(metrics, ignore_index=True),
              'prediction.csv': pd.concat(predictions, ignore_index=True)}
    for filename, table in tables.items():
        table.to_csv(dest/filename, index=False)
    (dest/'daily.partial.csv').unlink(missing_ok=True)
    files = {file: file_record(dest/file, root)['sha256'] for file in [*tables, *extra_files]}
    (dest/'protocol.json').write_text(json.dumps(dict(fingerprint=fingerprint,
        inputs=signatures, files=files, factors=factors, observations='natural, uncorrupted panel inputs',
        settlement_end=str(end.date()), seconds=time.monotonic()-started,
        aggregation='equal-weight daily mean of 41 independently executed factor accounts',
        controls='frozen models and actual-history adaptation; only test A vectors permuted'), indent=2)+'\n')


def summarize(output, markets, methods):
    for name in ['daily', 'performance', 'prediction']:
        pd.concat([pd.read_csv(output/'markets'/m/f'{name}.csv') for m in markets],
                  ignore_index=True).to_csv(output/f'{name}.csv', index=False)
    daily = pd.read_csv(output/'daily.csv')
    rows = []
    for market in markets:
        p = daily[daily.market == market].pivot(index='date', columns='method', values='net_return')
        for method in methods:
            gain = p[method]-p.original
            shuffled_gain = p['permuted_'+method]-p.permuted_original
            rows.append(dict(market=market, method=method,
                real_gain_pp=float(gain.mean()*252*100),
                permuted_gain_pp=float(shuffled_gain.mean()*252*100),
                repair_dependence_pp=float((gain-shuffled_gain).mean()*252*100)))
    pd.DataFrame(rows).to_csv(output/'comparison.csv', index=False)


def run(root, plan_path='configs/method_comparison.json', *, markets=None, resume=True, output=None):
    root = Path(root).resolve()
    plan = json.loads((root/plan_path).read_text())
    default_run = plan.get('run_directory',
        'runs/method_refinement' if plan.get('independent_refinement') else 'runs/method_comparison')
    output = (root/Path(output)).resolve() if output else root/default_run
    output.mkdir(parents=True, exist_ok=True)
    provider = DataProvider(root)
    directions = json.loads((root/plan['directions']).read_text())['directions']
    models, factors = fitted_models(provider, plan, output, directions, resume)
    markets = list(provider.plan['markets']) if markets is None else list(markets)
    if set(markets)-set(provider.plan['markets']):
        raise ValueError('Unknown requested market')
    for market in markets:
        run_market(provider, plan, market, models, factors, directions, output, resume)
    summarize(output, markets, plan['methods'])
    (output/'protocol.json').write_text(json.dumps(dict(plan=plan, markets=markets,
        factors=factors, complete=True), indent=2)+'\n')
    return output
