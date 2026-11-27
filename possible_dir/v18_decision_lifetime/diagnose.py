#!/usr/bin/env python3
"""Action-aligned old-vs-new decision diagnostics; see the frozen README protocol."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios
from scripts import run_unified_study as study

spec = importlib.util.spec_from_file_location('v18_original_replay', HERE.parent / 'v5_long/replay.py')
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)
OUT = ROOT / 'runs/v18_decision_lifetime'
DIMS = ['liq5', 'liq20', 'liq60', 'vol5', 'vol20', 'vol60']
WCOLS = [f'w_{x}' for x in DIMS]
BCANDS = ['original', 'liquidity_high_soft', 'liquidity_low_soft',
          'volatility_high_soft', 'volatility_low_soft']
FRAMEWORKS = ['B', 'M6_q']
TAIL = 42
TOL = 2e-11


def normalized(w):
    w = np.asarray(w, float)
    return w / max(1., np.abs(w).sum())


def b_tilt(frame, choice):
    if choice == 'original':
        return np.zeros(len(frame))
    feature, side, _ = choice.split('_')
    return (frame[feature].to_numpy() > 0 if side == 'high'
            else frame[feature].to_numpy() < 0).astype(float)


def m6_tilt(styles, w):
    # Match v5's arithmetic order and float32 artifact before replay.
    return ((styles * w).sum(axis=1) / max(1., np.abs(w).sum())).astype(np.float32).astype(float)


def transition(framework, old, new):
    if framework == 'B':
        if old == new:
            return 'unchanged'
        if old == 'original':
            return 'from_original'
        if new == 'original':
            return 'to_original'
        return 'same_dimension_flip' if old.split('_')[0] == new.split('_')[0] else 'dimension_change'
    old, new = np.asarray(old), np.asarray(new)
    if np.array_equal(old, new):
        return 'unchanged'
    if np.any(old * new < 0):
        return 'sign_flip'
    a, b = np.abs(normalized(old)), np.abs(normalized(new))
    if np.all(b <= a + 1e-12):
        return 'same_direction_weaker'
    if np.all(b >= a - 1e-12):
        return 'same_direction_stronger'
    return 'same_direction_reallocated'


def causal_bucket(value, history):
    past = np.asarray(history, float)
    past = past[np.isfinite(past)]
    if len(past) < 4 or not np.isfinite(value):
        return 'insufficient_history'
    return 'high' if value > np.median(past) else 'low'


def evidence_parts(values, old_pos, new_pos, window=126):
    """Rolling mean with lag 2: old/new window ends are exclusive positions p-1."""
    old_idx = set(range(old_pos - window - 1, old_pos - 1))
    new_idx = set(range(new_pos - window - 1, new_pos - 1))
    if min(old_idx | new_idx) < 0:
        raise ValueError('Insufficient history for evidence decomposition')
    added = values[sorted(new_idx - old_idx)].sum(axis=0) / window
    expired = -values[sorted(old_idx - new_idx)].sum(axis=0) / window
    return added, expired


def state_hash(states):
    return hashlib.sha256(json.dumps(states, sort_keys=True).encode()).hexdigest()


def target_distances(frame, factors, new_tilt, old_tilt, states, cfg):
    first = frame.date == frame.date.iloc[0]
    day = frame.loc[first]
    names = day.asset.to_numpy()
    eligible = day.eligible.to_numpy(bool)
    new = factors[:, first] * (1 + .5 * new_tilt[first])
    old = factors[:, first] * (1 + .5 * old_tilt[first])
    actual_gap, target_gap = [], []
    for j, state in enumerate(states):
        targets = []
        for scores in (new[j], old[j]):
            target = np.zeros(len(names) + 1)
            ok = np.flatnonzero(eligible)
            if len(ok) >= 2 and np.std(scores[ok]) >= 1e-12:
                ranked = ok[np.argsort(-scores[ok], kind='stable')][:cfg.topk]
                target[ranked] = cfg.investment_fraction / cfg.topk
            target[-1] = 1 - target[:-1].sum()
            targets.append(target)
        held = np.array([state['positions'].get(a, 0.) for a in names] + [state['cash']])
        held /= held.sum()
        actual_gap.append(.5 * np.abs(held - targets[0]).sum())
        target_gap.append(.5 * np.abs(targets[0] - targets[1]).sum())
    return float(np.mean(actual_gap)), float(np.mean(target_gap))


def terminal_distance(a, b):
    gaps = []
    for x, y in zip(a, b):
        names = sorted(set(x['positions']) | set(y['positions']))
        xx = np.array([x['positions'].get(k, 0.) for k in names] + [x['cash']])
        yy = np.array([y['positions'].get(k, 0.) for k in names] + [y['cash']])
        gaps.append(.5 * np.abs(xx / xx.sum() - yy / yy.sum()).sum())
    return float(np.mean(gaps))


def paired_daily(update, keep, market, framework, quarter, quarter_days, label_ends):
    if not update.index.equals(keep.index):
        raise AssertionError('Different dates in paired branches')
    out = pd.DataFrame(index=update.index)
    for name in ['net_return', 'turnover', 'cost', 'cash_weight']:
        out[f'update_{name}'], out[f'keep_{name}'] = update[name], keep[name]
    for branch in ['update', 'keep']:
        out[f'{branch}_gross_return'] = out[f'{branch}_net_return'] + out[f'{branch}_cost']
    out['market'], out['framework'], out['quarter'] = market, framework, quarter
    out['day'] = np.arange(len(out)) + 1
    out['quarter_days'] = quarter_days
    out['label_end'] = label_ends.reindex(out.index).to_numpy()
    out['phase'] = np.where(out.day <= quarter_days, 'decision_quarter', 'common_rule_tail')
    return out.rename_axis('date').reset_index()


def summarize_case(daily, metadata):
    n = int(daily.quarter_days.iloc[0])
    segments = {'d01_21': (0, 21), 'd22_42': (21, 42), 'd43_qend': (42, n),
                'quarter': (0, n), 'tail01_21': (n, n + 21), 'tail22_42': (n + 21, n + 42),
                'quarter_plus21': (0, n + 21), 'quarter_plus42': (0, n + 42)}
    wealth = {k: np.r_[1., np.cumprod(1 + daily[f'{k}_net_return'].to_numpy())] for k in ['update', 'keep']}
    out = []
    for name, (start, stop) in segments.items():
        if stop > len(daily) or stop <= start:
            continue
        part = daily.iloc[start:stop]
        row = {**metadata, 'segment': name, 'days': len(part), 'start': str(part.date.iloc[0].date()),
               'end': str(part.date.iloc[-1].date()), 'label_end': str(pd.Timestamp(part.label_end.max()).date())}
        for branch in ['update', 'keep']:
            for metric in ['net', 'gross']:
                row[f'{branch}_{metric}'] = float(np.prod(1 + part[f'{branch}_{metric}_return']) - 1)
            row[f'{branch}_cost_sum'] = float(part[f'{branch}_cost'].sum())
            row[f'{branch}_turnover_sum'] = float(part[f'{branch}_turnover'].sum())
        row['delta_net_pp'] = 100 * (row['update_net'] - row['keep_net'])
        row['delta_gross_pp'] = 100 * (row['update_gross'] - row['keep_gross'])
        row['delta_cost_pp'] = 100 * (row['update_cost_sum'] - row['keep_cost_sum'])
        row['wealth_contribution_pp'] = 100 * ((wealth['update'][stop] - wealth['update'][start])
                                             - (wealth['keep'][stop] - wealth['keep'][start]))
        row['matured_before_split'] = row['label_end'] < '2022-07-01'
        out.append(row)
    return out


def load_style(frame, market):
    keys = pd.MultiIndex.from_frame(frame[['date', 'asset']])
    old = pd.read_parquet(ROOT / f'runs/b_ml_v2/raw/{market}.parquet', columns=['date', 'asset', 'liq5', 'liq20', 'vol5', 'vol20'])
    new = pd.read_parquet(ROOT / f'runs/v5_long/raw/{market}.parquet')
    x = old.merge(new, on=['date', 'asset'], validate='one_to_one')
    x.date = pd.to_datetime(x.date)
    x[['liq60', 'vol60']] = x[['liq60', 'vol60']].fillna(0.)
    values = x.set_index(['date', 'asset']).reindex(keys)[DIMS].to_numpy(float)
    if not np.isfinite(values).all():
        raise AssertionError(f'{market}: missing stock style values')
    saved = pd.read_parquet(ROOT / f'runs/v5_long/m6_q/{market}/g_style.parquet')
    saved.date = pd.to_datetime(saved.date)
    g = saved.set_index(['date', 'asset']).reindex(keys).g_style.to_numpy(float)
    if not np.isfinite(g).all():
        raise AssertionError(f'{market}: missing saved tilt')
    return values, g


def fingerprint(plan, market):
    paths = [Path(__file__), ROOT / 'configs/unified_benchmark.json', ROOT / 'configs/factor_repair_us.json',
             ROOT / 'src/factor_repair/execution.py', ROOT / 'src/factor_repair/evaluation.py',
             ROOT / 'src/factor_repair/data.py', ROOT / 'src/factor_repair/expressions.py',
             ROOT / 'scripts/run_unified_study.py', HERE.parent / 'v5_long/replay.py',
             ROOT / 'runs/unified_six_markets/factor_directions.json',
             ROOT / f'runs/unified_six_markets/{market}/base_operations.csv',
             ROOT / f'runs/unified_six_markets/{market}/candidate_history.csv',
             ROOT / f'runs/unified_six_markets/{market}/daily.csv',
             ROOT / f'runs/v5_long/replay_m6_q/{market}/daily.csv', ROOT / 'runs/v5_long/m6_q/weights.csv',
             ROOT / f'runs/v5_long/m6_q/{market}/g_style.parquet',
             ROOT / f'runs/b_ml_v2/raw/{market}.parquet', ROOT / f'runs/v5_long/raw/{market}.parquet',
             ROOT / f'runs/b_ml_v2/shadow/{market}.parquet', ROOT / f'runs/v5_long/shadow/{market}.parquet',
             *sorted((ROOT / plan['data_root'] / 'panels' / market).glob('panel-*.parquet'))]
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode())
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        with path.open('rb') as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()


def run_market(plan, market, resume=False):
    began = time.monotonic()
    dest = OUT / market
    dest.mkdir(parents=True, exist_ok=True)
    key = fingerprint(plan, market)
    manifest = dest / 'protocol.json'
    if resume and manifest.exists() and json.loads(manifest.read_text()).get('input_fingerprint') == key:
        print(f'{market}: complete; fingerprint matches', flush=True)
        return
    print(f'{market}: loading inputs', flush=True)
    cfg = study.configuration(plan, market)
    frame = rp.online_frame(plan, market, cfg)
    styles, saved_g = load_style(frame, market)
    directions = rp.frozen_directions()
    operations = pd.read_csv(ROOT / f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter')
    history = pd.read_csv(ROOT / f'runs/unified_six_markets/{market}/candidate_history.csv')
    b_scores = history.pivot(index='quarter', columns='candidate', values='return')[BCANDS].sort_index()
    b_scores = b_scores.sub(b_scores.original, axis=0)
    weights = pd.read_csv(ROOT / 'runs/v5_long/m6_q/weights.csv',
                          usecols=['market', 'date', *WCOLS, *[f'base_{k}' for k in DIMS]], parse_dates=['date'])
    weights = weights[weights.market == market].sort_values('date').reset_index(drop=True)
    position = pd.Series(np.arange(len(weights)), index=pd.DatetimeIndex(weights.date))
    shadows = pd.concat([pd.read_parquet(ROOT / f'runs/{root}/shadow/{market}.parquet')
                         for root in ['b_ml_v2', 'v5_long']], ignore_index=True)
    shadows.date = pd.to_datetime(shadows.date)
    wide = shadows.pivot(index='date', columns='candidate', values='net_return')
    spread = pd.DataFrame({k: wide[f'{k}_high'] - wide[f'{k}_low'] for k in DIMS})
    spread = spread.reindex(pd.DatetimeIndex(weights.date)).fillna(0.).to_numpy()
    row_q = frame.date.dt.to_period('Q').astype(str)
    quarters = list(pd.unique(row_q))
    bounds = {q: np.flatnonzero((row_q == q).to_numpy()) for q in quarters}
    states = {f: [None] * len(cfg.factors) for f in FRAMEWORKS}
    baseline, paths, records, snapshots = [], [], [], {}
    pending = {}
    previous = None
    feature_history = {f: {k: [] for k in ['score_gap', 'holding_distance', 'target_distance']} for f in FRAMEWORKS}
    previous_regime = {f: None for f in FRAMEWORKS}
    regime_age = {f: 0 for f in FRAMEWORKS}
    checks = {'max_saved_tilt_error': 0., 'identical_decision_cases': 0,
              'max_identical_path_error': 0., 'max_evidence_identity_error': 0.}

    def finish(f, item, tail=None, tail_ends=None):
        up, keep, meta, ends = item
        if tail is not None:
            up = pd.concat([up, tail[0]])
            keep = pd.concat([keep, tail[1]])
            ends = pd.concat([ends, tail_ends])
        daily = paired_daily(up, keep, market, f, meta['quarter'], meta['quarter_days'], ends)
        if meta['transition'] == 'unchanged':
            error = max(float(np.max(np.abs(daily[f'update_{c}'] - daily[f'keep_{c}'])))
                        for c in ['net_return', 'cost', 'turnover'])
            checks['max_identical_path_error'] = max(checks['max_identical_path_error'], error)
            checks['identical_decision_cases'] += 1
            if error > TOL:
                raise AssertionError('Identical decisions produced different paths')
        paths.append(daily)
        records.extend(summarize_case(daily, meta))

    for qi, q in enumerate(quarters):
        idx = bounds[q]
        part = frame.iloc[idx].reset_index(drop=True)
        x = styles[idx]
        dates = pd.DatetimeIndex(part.date.unique())
        ends = part.groupby('date').label_end.max()
        pos = int(position.loc[dates[0]])
        w = weights.loc[pos, WCOLS].to_numpy(float)
        choices = {'B': str(operations.loc[q, 'candidate']), 'M6_q': w}
        tilts = {'B': b_tilt(part, choices['B']), 'M6_q': m6_tilt(x, w)}
        tilt_err = float(np.max(np.abs(tilts['M6_q'] - saved_g[idx])))
        checks['max_saved_tilt_error'] = max(checks['max_saved_tilt_error'], tilt_err)
        if tilt_err > 2e-7:
            raise AssertionError(f'{market}/{q}: native M6 tilt mismatch {tilt_err}')
        # Use the saved artifact verbatim for the reference branch.
        tilts['M6_q'] = saved_g[idx]
        ev = Evaluator(Panel(part, {'current': part}, {}, {}), cfg)
        ev.set_factor_directions(directions)
        env = ev.env('current')
        factors = np.asarray([env[f] for f in cfg.factors])
        eligible_case = qi > 0 and q != '2026Q2' and not (market == 'star50' and q == '2020Q3')
        for f in FRAMEWORKS:
            initial = states[f]
            snapshots[f'{f}/{q}'] = initial
            signals = factors * (1 + .5 * tilts[f])
            update = average_long_only_portfolios(part, signals, cfg, initial_states=initial, return_terminal_states=True)
            states[f] = update.attrs['terminal_states']
            baseline.append(update.reset_index().assign(market=market, framework=f, quarter=q))
            if f in pending:
                old_item, old_terminal = pending.pop(f)
                tail_dates = dates[:TAIL]
                mask = part.date.isin(tail_dates).to_numpy()
                tail_part = part.loc[mask].reset_index(drop=True)
                tail = average_long_only_portfolios(tail_part, signals[:, mask], cfg,
                                                   initial_states=old_terminal, return_terminal_states=True)
                old_item[2]['tail_end_holding_distance'] = terminal_distance(
                    tail.attrs['terminal_states'],
                    average_long_only_portfolios(tail_part, signals[:, mask], cfg,
                                                 initial_states=initial, return_terminal_states=True).attrs['terminal_states'])
                finish(f, old_item, (update.loc[tail_dates], tail), ends.loc[tail_dates])
            regime = choices[f] if f == 'B' else tuple(np.sign(w))
            old_age = regime_age[f]
            regime_age[f] = old_age + 1 if regime == previous_regime[f] else 1
            previous_regime[f] = regime
            if not eligible_case:
                continue
            old = previous['choices'][f]
            old_g = b_tilt(part, old) if f == 'B' else m6_tilt(x, old)
            kind = transition(f, old, choices[f])
            if kind == 'unchanged':
                # Match the reference artifact rounding exactly.
                old_g = tilts[f].copy()
            keep = average_long_only_portfolios(part, factors * (1 + .5 * old_g), cfg,
                                               initial_states=initial, return_terminal_states=True)
            hold_distance, target_distance = target_distances(part, factors, tilts[f], old_g, initial, cfg)
            meta = {'market': market, 'framework': f, 'quarter': q, 'decision_date': str(dates[0].date()),
                    'quarter_days': len(dates), 'old_decision_age_days': previous['days'],
                    'old_direction_age_quarters': old_age, 'transition': kind, 'changed': kind != 'unchanged',
                    'holding_distance': hold_distance, 'target_distance': target_distance,
                    'quarter_end_holding_distance': terminal_distance(states[f], keep.attrs['terminal_states']),
                    'initial_state_sha256': state_hash(initial),
                    'old_decision': old if f == 'B' else json.dumps(old.tolist()),
                    'new_decision': choices[f] if f == 'B' else json.dumps(w.tolist())}
            if f == 'B':
                past = b_scores.loc[b_scores.index < q].tail(3)
                evidence = past.tail(2)
                score = evidence.mean() if len(evidence) == 2 else pd.Series(0., index=BCANDS)
                native = str(score.drop('original').idxmax()) if score.drop('original').max() > 0 else 'original'
                if native != choices[f]:
                    raise AssertionError(f'{market}/{q}: B selection does not reproduce')
                used = history[history.quarter.isin(evidence.index)]
                if pd.to_datetime(used.max_label_end).max() >= dates[0]:
                    raise AssertionError('B used unsettled evidence')
                diff = pd.Series(0., index=BCANDS)
                diff[choices[f]] += 1
                diff[old] -= 1
                meta['score_gap'] = float(score @ diff)
                if len(past) == 3:
                    added, expired = .5 * float(past.iloc[-1] @ diff), -.5 * float(past.iloc[0] @ diff)
                    gap_change = float((past.iloc[-2:].mean() - past.iloc[:2].mean()) @ diff)
                else:
                    added = expired = gap_change = np.nan
                meta['evidence_available_through'] = str(pd.to_datetime(used.max_label_end).max().date())
            else:
                base = weights.loc[pos, [f'base_{k}' for k in DIMS]].to_numpy(float)
                oldbase = weights.loc[previous['pos'], [f'base_{k}' for k in DIMS]].to_numpy(float)
                diff = normalized(w) - normalized(old)
                meta['score_gap'] = 0. if not np.any(diff) else float(diff @ base)
                if previous['pos'] < 127 or not np.isfinite(np.r_[base, oldbase]).all():
                    # STAR50's initial quarters have no 126-day history. Preserve
                    # the native zero-weight decisions, never wrap negative indices.
                    added = expired = gap_change = np.nan
                else:
                    a, e = evidence_parts(spread, previous['pos'], pos)
                    # CSV and parquet round trips may differ at machine precision.
                    err = float(np.max(np.abs((base - oldbase) - (a + e))))
                    checks['max_evidence_identity_error'] = max(checks['max_evidence_identity_error'], err)
                    if err > 1e-10:
                        raise AssertionError(f'M6 evidence decomposition mismatch: {err}')
                    added, expired, gap_change = float(diff @ a), float(diff @ e), float(diff @ (base - oldbase))
                meta['evidence_available_through'] = str(weights.date.iloc[pos - 2].date())
            if np.isfinite(gap_change) and abs(added + expired - gap_change) > 1e-10:
                raise AssertionError('Evidence contributions do not sum to score change')
            meta.update({'new_evidence_contribution': added, 'expiry_contribution': expired,
                         'score_evidence_change': gap_change,
                         'evidence_driver': ('insufficient_history' if not np.isfinite(added) else
                                             'unchanged' if kind == 'unchanged' else
                                             'expiry' if abs(expired) > abs(added) else 'new_observations')})
            for name in feature_history[f]:
                meta[f'{name}_bucket'] = causal_bucket(meta[name], feature_history[f][name])
                feature_history[f][name].append(meta[name])
            pending[f] = ((update, keep, meta, ends), keep.attrs['terminal_states'])
        previous = {'choices': choices, 'pos': pos, 'days': len(dates)}
        print(f'{market} {q}: references and branches finished ({time.monotonic() - began:.0f}s)', flush=True)
    for f, (item, _) in pending.items():
        finish(f, item)
    base = pd.concat(baseline, ignore_index=True)
    validation = []
    for f in FRAMEWORKS:
        source, policy = ((ROOT / f'runs/unified_six_markets/{market}/daily.csv', 'market_state') if f == 'B'
                          else (ROOT / f'runs/v5_long/replay_m6_q/{market}/daily.csv', 'B_style_m6_q'))
        ref = pd.read_csv(source, parse_dates=['date'])
        ref = ref[ref.policy == policy].set_index('date').sort_index()
        actual = base[base.framework == f].set_index('date').sort_index()
        if not actual.index.equals(ref.index):
            raise AssertionError(f'{f}: reference date mismatch')
        for column in ['net_return', 'cost', 'turnover', 'cash_weight']:
            error = float(np.max(np.abs(actual[column] - ref[column])))
            validation.append({'market': market, 'framework': f, 'metric': column, 'max_abs_error': error})
            if error > TOL:
                raise AssertionError(f'{market}/{f}: reference mismatch {column}: {error}')
    base.to_parquet(dest / 'baseline_daily.parquet', index=False)
    pd.concat(paths, ignore_index=True).to_parquet(dest / 'paired_daily.parquet', index=False)
    pd.DataFrame(records).to_csv(dest / 'labels.csv', index=False)
    pd.DataFrame(validation).to_csv(dest / 'validation.csv', index=False)
    with gzip.open(dest / 'snapshots.json.gz', 'wt') as stream:
        json.dump(snapshots, stream)
    manifest.write_text(json.dumps({'status': 'complete', 'input_fingerprint': key, 'market': market,
                                    'seconds': time.monotonic() - began, 'factors': list(cfg.factors),
                                    'checks': checks, 'cases': len({(r['framework'], r['quarter']) for r in records})}, indent=2))
    print(f'{market}: COMPLETE; native references verified; {time.monotonic() - began:.0f}s', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--markets', nargs='+')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    plan = json.loads((ROOT / 'configs/unified_benchmark.json').read_text())
    for market in args.markets or list(plan['markets']):
        if market not in plan['markets']:
            p.error(f'Unknown market: {market}')
        run_market(plan, market, args.resume)


if __name__ == '__main__':
    main()
