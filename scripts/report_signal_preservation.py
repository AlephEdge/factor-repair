#!/usr/bin/env python3
"""Measure preservation of original A using frozen selected signals, without fitting.

Each score is the daily eligible-stock Spearman(A, F), averaged over valid
trading dates within each factor, then equally over the 41 factor means. An
identity transformation scores one. Preservation alone is not repair quality.
"""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')

import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from factor_repair.data_provider import DataProvider, file_record
from factor_repair.method_comparison import condition_signals

KEYS = ['date', 'asset']
VERSIONS = dict(condition='reference', payoff_calibration='profit_payoff',
    measurement_recovery='reference', learned_repair='profit_discrete',
    decision_focused='reference')
MODULES = {name: f'factor_repair.methods.{version if version != "reference" else name}'
           for name, version in VERSIONS.items() if name != 'condition'}
METHOD_FOLDERS = dict(payoff_calibration='runs/profit_refinement',
                      learned_repair='runs/profit_discrete_replay')
METRIC = dict(name='original_A_signal_preservation', pair='oriented original A versus final repaired F',
    statistic='Spearman rank correlation with average ties among observed eligible stocks on each date',
    minimum_stocks=5, constant_policy='undefined; never replaced with zero',
    aggregation='mean valid dates per factor; equal mean of the 41 factor means with defined means',
    missing_factor_policy='undefined factor means are excluded and explicitly counted',
    target_filter='none; label_valid and future target are never used',
    range=[-1, 1], interpretation='identity scores 1; preservation is not evidence of successful repair')


def preservation_daily(observations, signal, *, factors, directions, minimum_stocks=5):
    """Key-align paired signals and retain undefined days with explicit reasons."""
    factors = list(factors)
    if len(set(factors)) != len(factors) or not factors:
        raise ValueError('Select distinct, nonempty factors')
    if any(directions.get(f) not in (-1, 1) for f in factors):
        raise ValueError('Each factor needs an explicit orientation')
    if not set(KEYS + ['eligible'] + factors) <= set(observations):
        raise ValueError('Missing observation columns')
    if set(signal.columns) != set(KEYS + factors):
        raise ValueError('Final signal must contain exactly the original factor channels and keys')
    for frame in (observations, signal):
        if not frame.columns.is_unique or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
            raise ValueError('Signal and observation keys must be nonmissing and unique')
    if not observations.eligible.isin([0, 1, False, True]).all():
        raise ValueError('Eligibility must be binary')
    keys = pd.MultiIndex.from_frame(observations[KEYS])
    final = signal.set_index(KEYS)
    if len(final) != len(keys) or not final.index.difference(keys).empty or not keys.difference(final.index).empty:
        raise ValueError('Final signals must cover exactly the observation keys')
    a = observations[factors].to_numpy(float) * np.asarray([directions[f] for f in factors])
    f = final.reindex(keys)[factors].to_numpy(float)
    eligible = observations.eligible.to_numpy(bool)
    if not np.isfinite(a[eligible]).all() or not np.isfinite(f[eligible]).all():
        raise ValueError('Every observed eligible stock requires finite A and F')
    result = []
    for date, positions in observations.groupby('date', sort=True).indices.items():
        positions = np.asarray(positions)[eligible[positions]]
        n = len(positions)
        if n:
            x = rankdata(a[positions], axis=0, method='average')
            y = rankdata(f[positions], axis=0, method='average')
            x -= x.mean(axis=0); y -= y.mean(axis=0)
            sx = np.sum(x*x, axis=0); sy = np.sum(y*y, axis=0)
            ca, cf = sx == 0, sy == 0
            denominator = np.sqrt(sx*sy)
            valid = (~ca & ~cf) if n >= minimum_stocks else np.zeros(len(factors), dtype=bool)
            correlation = np.divide(np.sum(x*y, axis=0), denominator,
                                    out=np.full(len(factors), np.nan), where=valid)
        else:
            ca = cf = np.zeros(len(factors), dtype=bool)
            correlation = np.full(len(factors), np.nan)
        for j, factor in enumerate(factors):
            reason = ('insufficient_stocks' if n < minimum_stocks else
                      'constant_both' if ca[j] and cf[j] else
                      'constant_original' if ca[j] else 'constant_final' if cf[j] else 'valid')
            result.append(dict(date=date, factor=factor, rank_correlation=correlation[j],
                eligible_stock_count=n, paired_stock_count=n,
                constant_original=bool(ca[j]), constant_final=bool(cf[j]), status=reason))
    return pd.DataFrame(result)


def summarize_daily(daily, *, market, method, version, factors):
    """Factor-first aggregation; no negative-value clamping or zero imputation."""
    rows = []
    for factor in factors:
        group = daily.loc[daily.factor == factor]
        valid = group.rank_correlation.notna()
        rows.append(dict(market=market, method=method, version=version, factor=factor,
            rank_correlation=group.rank_correlation.mean(), valid_day_count=int(valid.sum()),
            total_day_count=len(group), undefined_day_count=int((~valid).sum()),
            constant_original_day_count=int(group.constant_original.sum()),
            constant_final_day_count=int(group.constant_final.sum()),
            constant_both_day_count=int((group.constant_original & group.constant_final).sum()),
            insufficient_stock_day_count=int((group.status == 'insufficient_stocks').sum()),
            coverage=float(valid.mean()) if len(group) else np.nan,
            eligible_stock_days=int(group.eligible_stock_count.sum()),
            paired_stock_days=int(group.paired_stock_count.sum())))
    table = pd.DataFrame(rows)
    counts = ['valid_day_count', 'total_day_count', 'undefined_day_count',
              'constant_original_day_count', 'constant_final_day_count',
              'constant_both_day_count', 'insufficient_stock_day_count',
              'eligible_stock_days', 'paired_stock_days']
    summary = dict(market=market, method=method, version=version,
        rank_correlation=table.rank_correlation.mean(),
        valid_factor_count=int(table.rank_correlation.notna().sum()), total_factor_count=len(factors),
        evaluated_date_count=int(daily.date.nunique()),
        evaluated_start=str(pd.to_datetime(daily.date).min().date()),
        evaluated_end=str(pd.to_datetime(daily.date).max().date()),
        **{name: int(table[name].sum()) for name in counts})
    summary['coverage'] = summary['valid_day_count']/summary['total_day_count'] if summary['total_day_count'] else np.nan
    summary['stock_coverage'] = summary['paired_stock_days']/summary['eligible_stock_days'] if summary['eligible_stock_days'] else np.nan
    return table, summary


def group_summary(summary, groups=None):
    """Equal market means; useful for a figure comparing regions and All."""
    groups = groups or dict(US=['sp500', 'nasdaq100'],
        CN=['csi300', 'star50', 'sse50', 'csi1000'], All=list(summary.market.unique()))
    rows = []
    for group, markets in groups.items():
        part = summary[summary.market.isin(markets)]
        for (method, version), block in part.groupby(['method', 'version'], sort=False):
            rows.append(dict(group=group, method=method, version=version,
                rank_correlation=block.rank_correlation.mean(), market_count=len(block),
                expected_market_count=len(markets), coverage=block.coverage.mean(),
                valid_factor_count=int(block.valid_factor_count.sum()),
                total_factor_count=int(block.total_factor_count.sum())))
    return pd.DataFrame(rows)


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def _assert_source(protocol, module):
    """The live predictor must be the exact implementation recorded at fitting."""
    inputs = protocol['inputs']
    expected = ([inputs['method_source']] if 'method_source' in inputs else inputs['sources'])
    path = Path(module.__file__).resolve()
    sources = {record['path']: record['sha256'] for record in expected}
    relative = path.relative_to(ROOT).as_posix()
    if sources.get(relative) != file_record(path, ROOT)['sha256']:
        raise ValueError(f'Frozen predictor source differs from fitted protocol: {relative}')
    # The discrete predictor delegates its basis construction to this module.
    if module.__name__.endswith('profit_discrete'):
        basis = ROOT/'src/factor_repair/methods/refined_learned_repair.py'
        if sources.get(basis.relative_to(ROOT).as_posix()) != file_record(basis, ROOT)['sha256']:
            raise ValueError('Discrete basis source differs from fitted protocol')


def _checkpoints(market, quarters):
    paths = []
    for method in MODULES:
        if method in METHOD_FOLDERS:
            base = ROOT/METHOD_FOLDERS[method]/'markets'/market/method
            paths.append(base/'protocol.json')
            for quarter in quarters:
                paths.extend([base/'fits'/quarter/'checkpoint.pkl', base/'fits'/quarter/'fit_record.json'])
        else:
            base = ROOT/'runs/method_comparison/models'/method
            paths.extend([base/'model.pkl', base/'protocol.json'])
    return paths


def _predict(method, market, observations, factors, directions):
    module = import_module(MODULES[method])
    if method not in METHOD_FOLDERS:
        folder = ROOT/'runs/method_comparison/models'/method
        _assert_source(json.loads((folder/'protocol.json').read_text()), module)
        # These are trusted local project checkpoints, never remote pickle inputs.
        with (folder/'model.pkl').open('rb') as stream:
            model = pickle.load(stream)
        return module.predict(model, observations, factors=factors, directions=directions)
    folder = ROOT/METHOD_FOLDERS[method]/'markets'/market/method
    protocol = json.loads((folder/'protocol.json').read_text())
    if not protocol.get('complete'):
        raise ValueError(f'Incomplete frozen replay: {folder}')
    _assert_source(protocol, module)
    pieces = []
    for quarter, frame in observations.groupby(observations.date.dt.to_period('Q'), sort=True):
        fit = folder/'fits'/str(quarter)
        checkpoint = fit/'checkpoint.pkl'
        saved = json.loads((fit/'fit_record.json').read_text())
        if saved['sha256'] != file_record(checkpoint, ROOT)['sha256']:
            raise ValueError(f'Frozen checkpoint digest mismatch: {checkpoint}')
        with checkpoint.open('rb') as stream:
            model = pickle.load(stream)
        pieces.append(module.predict(model, frame.reset_index(drop=True), factors=factors, directions=directions))
    return pd.concat(pieces, ignore_index=True)


def run_market(provider, market, reference, output, *, resume=True):
    started = time.monotonic()
    factors = list(provider.factors)
    if len(factors) != 41:
        raise ValueError('This report requires all 41 frozen factors')
    dates = pd.DatetimeIndex(sorted(reference.loc[(reference.market == market) & (reference.method == 'original'), 'date'].unique()))
    if not len(dates):
        raise ValueError(f'No evaluated reference dates for {market}')
    for method in ('condition', 'measurement_recovery', 'decision_focused'):
        other = pd.DatetimeIndex(sorted(reference.loc[(reference.market == market) & (reference.method == method), 'date'].unique()))
        if not dates.equals(other):
            raise ValueError(f'Reference evaluation dates differ for {market}/{method}')
    quarters = dates.to_period('Q').astype(str).unique()
    directions_path = ROOT/'runs/unified_six_markets/factor_directions.json'
    directions = json.loads(directions_path.read_text())['directions']
    panels = sorted((provider.data_root/'panels'/market).glob('panel-202[456].parquet'))
    source_paths = [Path(__file__), ROOT/'src/factor_repair/data_provider.py',
                    ROOT/'src/factor_repair/method_comparison.py',
                    *sorted((ROOT/'src/factor_repair/methods').glob('*.py'))]
    input_paths = [provider.plan_path, provider.definitions_path, directions_path,
        ROOT/'runs/profit_refinement/reference/method_daily.csv',
        ROOT/'runs/unified_six_markets'/market/'base_operations.csv',
        *_checkpoints(market, quarters)]
    inputs = dict(market=market, metric=METRIC, versions=VERSIONS,
        factors=factors, directions=directions, observed_period=['2024-01-01', '2026-05-31'],
        exact_evaluated_dates=[str(date.date()) for date in dates],
        data=[file_record(path, ROOT) for path in panels],
        sources=[file_record(path, ROOT) for path in source_paths],
        artifacts=[file_record(path, ROOT) for path in input_paths],
        runtime=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, cpu_threads=2))
    fingerprint = _signature(inputs)
    dest = output/'markets'/market
    dest.mkdir(parents=True, exist_ok=True)
    protocol_path = dest/'protocol.json'
    if resume and protocol_path.exists():
        old = json.loads(protocol_path.read_text())
        if old.get('complete') and old['fingerprint'] == fingerprint and all(
                (dest/name).exists() and file_record(dest/name, ROOT)['sha256'] == digest
                for name, digest in old['files'].items()):
            print(f'Reuse preservation {market}', flush=True)
            return
    data = provider.load(market, start='2024-01-01', end='2026-05-31')
    observations = data.observations.loc[data.observations.date.isin(dates)].reset_index(drop=True)
    if not pd.DatetimeIndex(sorted(observations.date.unique())).equals(dates):
        raise ValueError(f'Observations do not cover evaluated dates for {market}')
    all_daily, all_factors, summaries = [], [], []
    for method, version in VERSIONS.items():
        if method == 'condition':
            operations = pd.read_csv(ROOT/'runs/unified_six_markets'/market/'base_operations.csv')
            signal = condition_signals(observations, factors, directions, operations)
        else:
            signal = _predict(method, market, observations, factors, directions)
        daily = preservation_daily(observations, signal, factors=factors, directions=directions)
        factor_table, summary = summarize_daily(daily, market=market, method=method, version=version, factors=factors)
        daily['market'] = market; daily['method'] = method; daily['version'] = version
        all_daily.append(daily); all_factors.append(factor_table); summaries.append(summary)
        print(f'{market} {method}: rho={summary["rank_correlation"]:.6f}; coverage={summary["coverage"]:.4%}; {time.monotonic()-started:.1f}s', flush=True)
        del signal
    pd.concat(all_daily, ignore_index=True).to_csv(dest/'daily_factor.csv.gz', index=False, compression='gzip')
    pd.concat(all_factors, ignore_index=True).to_csv(dest/'per_factor.csv', index=False)
    pd.DataFrame(summaries).to_csv(dest/'summary.csv', index=False)
    _save(protocol_path, dict(complete=True, fingerprint=fingerprint, inputs=inputs,
        data_provenance=data.provenance, elapsed_seconds=time.monotonic()-started,
        no_fitting=True, no_backtest=True,
        files={name: file_record(dest/name, ROOT)['sha256'] for name in ('daily_factor.csv.gz', 'per_factor.csv', 'summary.csv')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markets', nargs='+')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/profit_refinement/preservation')
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    provider = DataProvider(ROOT)
    markets = args.markets or list(provider.plan['markets'])
    if not set(markets) <= set(provider.plan['markets']):
        raise ValueError('Unknown market')
    import pyarrow
    pyarrow.set_cpu_count(2); pyarrow.set_io_thread_count(2)
    reference = pd.read_csv(ROOT/'runs/profit_refinement/reference/method_daily.csv', usecols=['date', 'market', 'method'], parse_dates=['date'])
    for market in markets:
        run_market(provider, market, reference, output, resume=not args.no_resume)
    summaries = pd.concat([pd.read_csv(output/'markets'/market/'summary.csv') for market in markets], ignore_index=True)
    factors = pd.concat([pd.read_csv(output/'markets'/market/'per_factor.csv') for market in markets], ignore_index=True)
    summaries.to_csv(output/'summary.csv', index=False)
    factors.to_csv(output/'per_factor.csv', index=False)
    group_summary(summaries).to_csv(output/'group_summary.csv', index=False)
    daily = pd.concat([pd.read_csv(output/'markets'/market/'daily_factor.csv.gz') for market in markets], ignore_index=True)
    daily.to_csv(output/'daily_factor.csv.gz', index=False, compression='gzip')
    protocol = dict(complete=True, metric=METRIC, versions=VERSIONS, markets=markets,
        fingerprint=_signature({m: json.loads((output/'markets'/m/'protocol.json').read_text())['fingerprint'] for m in markets}),
        market_protocols=[file_record(output/'markets'/m/'protocol.json', ROOT) for m in markets],
        elapsed_seconds=time.monotonic()-started,
        actual_summary_range=[float(summaries.rank_correlation.min()), float(summaries.rank_correlation.max())],
        actual_factor_mean_range=[float(factors.rank_correlation.min()), float(factors.rank_correlation.max())],
        actual_daily_factor_range=[float(daily.rank_correlation.min()), float(daily.rank_correlation.max())],
        valid_factor_days=int(summaries.valid_day_count.sum()),
        undefined_factor_days=int(summaries.undefined_day_count.sum()),
        total_factor_days=int(summaries.total_day_count.sum()),
        no_fitting=True, no_backtest=True, cpu_threads=2,
        files={name: file_record(output/name, ROOT)['sha256'] for name in ('summary.csv', 'per_factor.csv', 'daily_factor.csv.gz', 'group_summary.csv')})
    _save(output/'protocol.json', protocol)
    print(json.dumps({key: protocol[key] for key in ('elapsed_seconds', 'actual_summary_range', 'actual_factor_mean_range', 'actual_daily_factor_range', 'valid_factor_days', 'undefined_factor_days', 'total_factor_days')}), flush=True)


if __name__ == '__main__':
    main()
