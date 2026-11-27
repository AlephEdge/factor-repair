#!/usr/bin/env python3
"""Same-holdings monthly repair activation forks, with a common-rule tail."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('v20_cap_helpers', HERE.parent / 'v19_loss_diagnosis/replay_cap5.py')
cap_helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap_helpers)
v18 = cap_helpers.v18
from factor_repair.data import Panel
from factor_repair.evaluation import Evaluator
from factor_repair.execution import average_long_only_portfolios

OUT = ROOT / 'runs/v20_repair_necessity'
FRAMEWORKS = ['B', 'M6_q']
ACTION, TAIL = 21, 42
SEGMENTS = {'action21': (0, 21), 'tail01_21': (21, 42), 'tail22_42': (42, 63),
            'total42': (0, 42), 'total63': (0, 63)}
TOL = 2e-11


def intervene(factors, tilt, date_positions, strength):
    """Scale the already normalized tilt; restore native g on session 22."""
    multiplier = np.where(np.asarray(date_positions) < ACTION, strength, 1.)
    return factors * (1 + .5 * tilt * multiplier)


def ideal_targets(factors, eligible, topk):
    out = np.zeros(factors.shape, bool)
    names = np.flatnonzero(eligible)
    if len(names) < 2:
        return out
    scores = factors[:, names]
    ordered = np.argsort(-scores, axis=1, kind='stable')[:, :topk]
    out[np.arange(len(factors))[:, None], names[ordered]] = True
    out[np.std(scores, axis=1) < 1e-12] = False
    return out


def ideal_diagnostics(frame, factors, tilts, cfg):
    """Unconstrained, equal-weight target proxies; not executed sleeve returns."""
    dates, data = [], {f: [] for f in FRAMEWORKS}
    for date, indices in frame.groupby('date', sort=True).indices.items():
        part = frame.iloc[indices]
        values = factors[:, indices]
        base = ideal_targets(values, part.eligible.to_numpy(bool), cfg.topk)
        mark = part.mark_return.to_numpy(float)
        for framework in FRAMEWORKS:
            target = ideal_targets(values * (1 + .5 * tilts[framework][indices]), part.eligible.to_numpy(bool), cfg.topk)
            delta = target.astype(float) - base
            edge = delta @ mark * cfg.investment_fraction / cfg.topk
            replacement = np.abs(delta).sum(axis=1) / (2 * cfg.topk)
            sacrifice = -(delta * values).sum(axis=1) / cfg.topk
            data[framework].append((edge, replacement, float(sacrifice.mean())))
        dates.append(date)
    result = {}
    for framework in FRAMEWORKS:
        edge = pd.DataFrame(np.stack([r[0] for r in data[framework]]), index=pd.DatetimeIndex(dates))
        replacement = pd.DataFrame(np.stack([r[1] for r in data[framework]]), index=edge.index)
        result[framework] = (edge, replacement, np.array([r[2] for r in data[framework]]))
    return result


def known_target_features(edge, replacement):
    rolling = edge.rolling(ACTION).sum()
    active = replacement.rolling(ACTION).sum() > 1e-14
    breadth = ((rolling > 0) & active).sum(axis=1) / active.sum(axis=1).replace(0, np.nan)
    # Missing warmup is not a zero observation.
    breadth[rolling.isna().any(axis=1)] = np.nan
    return pd.DataFrame({'shadow_edge21': edge.mean(axis=1).rolling(ACTION).sum().shift(2),
                         'shadow_breadth21': breadth.shift(2),
                         'shadow_active_sleeves21': active.sum(axis=1).where(rolling.notna().all(axis=1)).shift(2)}, index=edge.index)


def feature_flags(features):
    result = features.sort_values(['market', 'framework', 'cap', 'date']).copy()
    for col, source in [('negative_shadow', 'shadow_edge21'), ('recent_actual_hurt', 'actual_repair21')]:
        result[col] = np.where(result[source].notna(), (result[source] < 0).astype(float), np.nan)
    result['narrow_breadth'] = np.where(result.shadow_breadth21.notna(), (result.shadow_breadth21 < .5).astype(float), np.nan)
    for source, dest in [('rank_sacrifice', 'high_rank_sacrifice'), ('holding_gap_full', 'high_holding_gap')]:
        median = result.groupby(['market', 'framework', 'cap'])[source].transform(lambda x: x.expanding(4).median().shift(1))
        result[dest] = np.where(median.notna() & result[source].notna(), (result[source] > median).astype(float), np.nan)
        result[dest + '_threshold'] = median
    return result


def summarize(daily, meta):
    out = []
    wealth = {arm: np.r_[1., np.cumprod(1 + daily[f'{arm}_net_return'].to_numpy())] for arm in ['full', 'half', 'off']}
    for segment, (start, stop) in SEGMENTS.items():
        if stop > len(daily):
            continue
        sub = daily.iloc[start:stop]
        ends = pd.to_datetime(sub.label_end)
        maturity = ends.max()
        period = 'early' if maturity < pd.Timestamp('2022-07-01') else ('late' if daily.date.iloc[0] >= pd.Timestamp('2022-07-01') else 'boundary')
        for arm in ['half', 'off']:
            row = {**meta, 'arm': arm, 'segment': segment, 'days': len(sub), 'start': sub.date.iloc[0],
                   'end': sub.date.iloc[-1], 'label_end': maturity, 'period': period,
                   'complete63': len(daily) == ACTION + TAIL}
            for name in ['full', arm]:
                row[name + '_net'] = float(np.prod(1 + sub[name + '_net_return']) - 1)
                row[name + '_gross'] = float(np.prod(1 + sub[name + '_net_return'] + sub[name + '_cost']) - 1)
                for metric in ['cost', 'turnover']:
                    row[name + '_' + metric] = float(sub[name + '_' + metric].sum())
            row['delta_net_pp'] = 100 * (row[arm + '_net'] - row['full_net'])
            row['delta_gross_pp'] = 100 * (row[arm + '_gross'] - row['full_gross'])
            row['delta_cost_pp'] = 100 * (row[arm + '_cost'] - row['full_cost'])
            row['delta_turnover'] = row[arm + '_turnover'] - row['full_turnover']
            row['wealth_contribution_pp'] = 100 * ((wealth[arm][stop] - wealth[arm][start]) - (wealth['full'][stop] - wealth['full'][start]))
            out.append(row)
    return out


def reference(market, framework, cap):
    if cap == 10:
        return cap_helpers.source(market, framework)
    data = pd.read_parquet(ROOT / f'runs/v19_loss_diagnosis/cap05/{market}/daily.parquet')
    return data[data.version == framework].set_index('date').sort_index()


def run(plan, market, resume=False):
    began = time.monotonic()
    dest = OUT / market
    dest.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((v18.fingerprint(plan, market) + Path(__file__).read_text()
                          + (HERE.parent / 'v19_loss_diagnosis/replay_cap5.py').read_text()).encode()).hexdigest()
    manifest = dest / 'protocol.json'
    if resume and manifest.exists() and json.loads(manifest.read_text()).get('fingerprint') == key:
        print(f'{market}: complete, fingerprint matches', flush=True)
        return
    cfgs = {cap: v18.study.configuration({**plan, 'daily_drop_fraction_of_holdings': cap/100}, market) for cap in [5, 10]}
    cfg = cfgs[10]
    identical = cfgs[5].n_drop == cfg.n_drop
    caps = [10] if identical else [5, 10]
    frame = v18.rp.online_frame(plan, market, cfg)
    if not (frame.feature_date < frame.date).all():
        raise AssertionError('Feature timing violation')
    months = frame.date.dt.to_period('M').astype(str)
    quarters = frame.date.dt.to_period('Q').astype(str)
    dates = pd.DatetimeIndex(frame.date.unique())
    datepos = dates.get_indexer(frame.date)
    month_bounds = [(m, int(ix[0]), int(ix[-1])+1) for m, ix in frame.groupby(months, sort=True).indices.items()]
    date_bounds = np.r_[np.flatnonzero(np.r_[True, datepos[1:] != datepos[:-1]]), len(frame)]
    label_ends = frame.groupby('date').label_end.max().reindex(dates)
    source_dates = frame.groupby('date').feature_date.max().reindex(dates)
    choices = pd.read_csv(ROOT / f'runs/unified_six_markets/{market}/base_operations.csv').set_index('quarter').candidate
    b = np.zeros(len(frame))
    for quarter in pd.unique(quarters):
        ix = np.flatnonzero((quarters == quarter).to_numpy())
        b[ix] = v18.b_tilt(frame.iloc[ix], str(choices.loc[quarter]))
    saved = pd.read_parquet(ROOT / f'runs/v5_long/m6_q/{market}/g_style.parquet')
    saved.date = pd.to_datetime(saved.date)
    g = saved.set_index(['date', 'asset']).reindex(pd.MultiIndex.from_frame(frame[['date', 'asset']])).g_style.to_numpy(float)
    if not np.isfinite(g).all():
        raise AssertionError('Missing M6 g')
    tilts = {'B': b, 'M6_q': g, 'A': np.zeros(len(frame))}
    # Temporary float64 memmap bounds memory without changing rank ties.
    rank_path = dest / 'temporary_ranks.npy'
    factors = np.lib.format.open_memmap(rank_path, mode='w+', dtype=np.float64, shape=(len(cfg.factors), len(frame)))
    directions = v18.rp.frozen_directions()
    states = {(cap, fw): [{'cash': 1., 'positions': {}} for _ in cfg.factors] for cap in caps for fw in ['A', *FRAMEWORKS]}
    snapshots, baseline, target_history = {}, [], {fw: [] for fw in FRAMEWORKS}
    checks = []
    print(f'{market}: {len(dates)} dates, {len(month_bounds)} months; caps {caps}; preparing continuous accounts', flush=True)
    for mi, (month, lo, hi) in enumerate(month_bounds):
        part = frame.iloc[lo:hi].reset_index(drop=True)
        evaluator = Evaluator(Panel(part, {'part': part}, {}, {}), cfg)
        evaluator.set_factor_directions(directions)
        env = evaluator.env('part')
        values = np.array([env[f] for f in cfg.factors])
        factors[:, lo:hi] = values
        local = {fw: tilts[fw][lo:hi] for fw in FRAMEWORKS}
        diagnostics = ideal_diagnostics(part, values, local, cfg)
        for fw in FRAMEWORKS:
            target_history[fw].append(diagnostics[fw])
        for cap in caps:
            for fw in ['A', *FRAMEWORKS]:
                initial = states[cap, fw]
                if fw != 'A':
                    snapshots[f'{cap}/{fw}/{month}'] = initial
                result = average_long_only_portfolios(part, values * (1 + .5 * tilts[fw][lo:hi]), cfgs[cap],
                                                     initial_states=initial, return_terminal_states=True)
                states[cap, fw] = result.attrs.pop('terminal_states')
                baseline.append(result.reset_index().assign(cap=cap, framework=fw, market=market))
        if mi % 12 == 0:
            print(f'{market}: baseline {month}, {time.monotonic()-began:.0f}s', flush=True)
    factors.flush()
    baseline = pd.concat(baseline, ignore_index=True)
    references = {}
    for cap in caps:
        for fw in ['A', *FRAMEWORKS]:
            actual = baseline[(baseline.cap == cap) & (baseline.framework == fw)].set_index('date').sort_index()
            ref = reference(market, fw, cap)
            if not actual.index.equals(ref.index):
                raise AssertionError('Reference date mismatch')
            for metric in ['net_return', 'cost', 'turnover']:
                error = float(np.max(np.abs(actual[metric] - ref[metric])))
                checks.append({'check': 'continuous_reference', 'cap': cap, 'framework': fw, 'metric': metric, 'error': error})
                if error > TOL:
                    raise AssertionError(f'{market}/{fw}/{cap}/{metric} mismatch {error}')
            references[cap, fw] = actual
    if identical:
        for fw in ['A', *FRAMEWORKS]:
            for metric in ['net_return', 'cost', 'turnover']:
                error = float(np.max(np.abs(reference(market, fw, 5)[metric] - references[10, fw][metric])))
                checks.append({'check': 'identical_effective_cap', 'cap': 5, 'framework': fw, 'metric': metric, 'error': error})
                if error > TOL:
                    raise AssertionError('Identical caps differ')
    target_features = {}
    target_output = []
    for fw in FRAMEWORKS:
        edge = pd.concat([x[0] for x in target_history[fw]])
        replacement = pd.concat([x[1] for x in target_history[fw]])
        feature = known_target_features(edge, replacement)
        feature['replacement_fraction'] = replacement.mean(axis=1)
        feature['rank_sacrifice'] = np.concatenate([x[2] for x in target_history[fw]])
        target_features[fw] = feature
        # Preserve factor-level diagnostics for audit; only lagged summaries enter decisions.
        raw = pd.DataFrame({'date': np.repeat(edge.index.to_numpy(), len(cfg.factors)),
                            'factor': np.tile(list(cfg.factors), len(edge)), 'framework': fw,
                            'target_edge': edge.to_numpy().ravel(), 'replacement': replacement.to_numpy().ravel()})
        target_output.append(raw)
    pd.concat(target_output, ignore_index=True).to_parquet(dest / 'target_diagnostics.parquet', index=False)
    del target_history, target_output, saved, evaluator, env, diagnostics
    keep = ['date', 'asset', 'eligible', 'can_buy', 'can_sell', 'mark_return', 'stale_mark', 'benchmark_return']
    frame = frame[keep].copy()
    labels, features, paired = [], [], []
    for mi, (month, lo, _) in enumerate(month_bounds):
        if market == 'star50' and month == '2020-07':
            continue
        start_pos = int(datepos[lo])
        stop_pos = min(len(dates), start_pos + ACTION + TAIL)
        if stop_pos - start_pos < ACTION:
            continue
        hi = int(date_bounds[stop_pos])
        part = frame.iloc[lo:hi].reset_index(drop=True)
        values = np.asarray(factors[:, lo:hi])
        positions = datepos[lo:hi] - start_pos
        date = dates[start_pos]
        past_end = dates[start_pos-2] if start_pos >= 2 else pd.NaT
        past_label_end = label_ends.loc[past_end] if pd.notna(past_end) else pd.NaT
        if pd.notna(past_label_end) and past_label_end >= date:
            raise AssertionError('Unsettled outcome entered a feature')
        for cap in caps:
            for fw in FRAMEWORKS:
                initial = snapshots[f'{cap}/{fw}/{month}']
                state_hash = v18.state_hash(initial)
                tilt = tilts[fw][lo:hi]
                identity = not np.any(tilt[positions < ACTION] != 0)
                full = references[cap, fw].iloc[start_pos:stop_pos]
                daily = pd.DataFrame({'date': full.index.to_numpy(), 'label_end': label_ends.iloc[start_pos:stop_pos].to_numpy(),
                                      'day': np.arange(len(full)) + 1})
                for col in ['net_return', 'cost', 'turnover', 'cash_weight']:
                    daily['full_' + col] = full[col].to_numpy()
                for arm, strength in [('half', .5), ('off', 0.)]:
                    result = average_long_only_portfolios(part, intervene(values, tilt, positions, strength), cfgs[cap], initial_states=initial)
                    for col in ['net_return', 'cost', 'turnover', 'cash_weight']:
                        daily[arm + '_' + col] = result[col].to_numpy()
                    if identity:
                        error = float(np.max(np.abs(result.net_return.to_numpy() - full.net_return.to_numpy())))
                        checks.append({'check': 'zero_tilt_identity', 'cap': cap, 'framework': fw, 'metric': arm, 'month': month, 'error': error})
                        if error > TOL:
                            raise AssertionError('Zero tilt changed returns')
                if v18.state_hash(initial) != state_hash:
                    raise AssertionError('Branch mutated shared state')
                # A nontrivial first window validates direct full replay against the monthly stream.
                if mi == (1 if market == 'star50' else 0):
                    direct = average_long_only_portfolios(part, intervene(values, tilt, positions, 1.), cfgs[cap], initial_states=initial)
                    for col in ['net_return', 'cost', 'turnover']:
                        error = float(np.max(np.abs(direct[col].to_numpy() - full[col].to_numpy())))
                        checks.append({'check': 'full_window_reference', 'cap': cap, 'framework': fw, 'metric': col, 'error': error})
                        if error > TOL:
                            raise AssertionError('Full window replay differs')
                first_stop = int(date_bounds[start_pos+1] - lo)
                first = part.iloc[:first_stop].copy()
                gap_full, _ = v18.target_distances(first, values[:, :first_stop], tilt[:first_stop], np.zeros(first_stop), initial, cfgs[cap])
                gap_off, _ = v18.target_distances(first, values[:, :first_stop], np.zeros(first_stop), tilt[:first_stop], initial, cfgs[cap])
                actual = np.log1p(references[cap, fw].net_return) - np.log1p(references[cap, 'A'].net_return)
                feat = {'market': market, 'framework': fw, 'cap': cap, 'month': month, 'date': date,
                        'feature_date': source_dates.loc[date], 'return_known_through': past_end,
                        'return_label_end': past_label_end, 'holding_gap_full': gap_full, 'holding_gap_off': gap_off,
                        'actual_repair21': actual.rolling(ACTION).sum().shift(2).loc[date],
                        **target_features[fw].loc[date].to_dict()}
                features.append(feat)
                meta = {'market': market, 'framework': fw, 'cap': cap, 'month': month, 'decision_date': date,
                        'effective_cap': cfgs[cap].n_drop / cfgs[cap].topk, 'initial_state_hash': state_hash,
                        'zero_tilt_action': identity, 'reused_identical_cap': False}
                labels.extend(summarize(daily, meta))
                paired.append(daily.assign(market=market, framework=fw, cap=cap, month=month))
        if mi % 6 == 0:
            print(f'{market}: forks {month}, {time.monotonic()-began:.0f}s', flush=True)
    labels = pd.DataFrame(labels)
    features = pd.DataFrame(features)
    paired = pd.concat(paired, ignore_index=True)
    if identical:
        labels = pd.concat([labels, labels.assign(cap=5, reused_identical_cap=True)], ignore_index=True)
        features = pd.concat([features, features.assign(cap=5)], ignore_index=True)
        paired = pd.concat([paired, paired.assign(cap=5)], ignore_index=True)
        baseline = pd.concat([baseline, baseline.assign(cap=5)], ignore_index=True)
    labels.to_csv(dest / 'labels.csv', index=False)
    feature_flags(features).to_csv(dest / 'features.csv', index=False)
    paired.to_parquet(dest / 'paired_daily.parquet', index=False)
    baseline.to_parquet(dest / 'baseline_daily.parquet', index=False)
    pd.DataFrame(checks).to_csv(dest / 'validation.csv', index=False)
    with gzip.open(dest / 'snapshots.json.gz', 'wt') as handle:
        json.dump(snapshots, handle, separators=(',', ':'))
    del factors, values
    rank_path.unlink()  # Only this run's explicitly temporary rank cache.
    manifest.write_text(json.dumps({'status': 'complete', 'fingerprint': key, 'market': market,
                                   'seconds': time.monotonic()-began, 'dates': len(dates), 'caps_executed': caps,
                                   'identical_caps_reused': identical, 'action_days': ACTION, 'tail_days': TAIL,
                                   'cases_per_arm_segment': labels.groupby(['cap', 'framework', 'arm', 'segment']).size().to_dict().__str__(),
                                   'max_reference_error': float(pd.DataFrame(checks).error.max())}, indent=2))
    print(f'{market}: COMPLETE in {time.monotonic()-began:.0f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markets', nargs='+')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    plan = json.loads((ROOT / 'configs/unified_benchmark.json').read_text())
    for market in args.markets or list(plan['markets']):
        if market not in plan['markets']:
            parser.error(market)
        run(plan, market, args.resume)


if __name__ == '__main__':
    main()
