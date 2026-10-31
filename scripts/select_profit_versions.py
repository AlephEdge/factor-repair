"""Retrospective development choice of one complete version per method."""
from copy import deepcopy

import numpy as np
import pandas as pd


def retain_best_versions(tables, protocol, reference, reference_protocol):
    """Choose by equal-market mean net CAGR; never mix winners by market.

    Candidate and reference trial results remain in the profit comparison.
    The selected display is a development selection, not an independent test.
    """
    tables = {name: table.copy() for name, table in tables.items()}
    protocol = deepcopy(protocol)
    plan = protocol['plan']
    methods, markets = plan['methods'], plan['markets']
    choice, scores = {}, {}
    for method in methods:
        values = []
        for source in (reference, tables):
            part = source['performance'].loc[source['performance'].method.eq(method)]
            if (len(part) != len(markets) or set(part.market) != set(markets)
                    or not np.isfinite(part.annual_return).all()):
                raise ValueError(f'{method}: version comparison requires all markets')
            values.append(float(part.annual_return.mean()))
        choice[method] = 'candidate' if values[1] > values[0]+1e-12 else 'reference'
        scores[method] = dict(reference_mean_net_cagr=values[0], candidate_mean_net_cagr=values[1],
                              selected=choice[method])
    originals = {'original', 'permuted_original'}
    for name in ('daily', 'performance', 'prediction'):
        parts = [reference[name].loc[reference[name].method.isin(originals)].copy()]
        for method in methods:
            source = tables if choice[method] == 'candidate' else reference
            names = {method, 'permuted_'+method}
            parts.append(source[name].loc[source[name].method.isin(names)].copy())
        merged = pd.concat(parts, ignore_index=True)
        tables[name] = pd.concat([merged.loc[merged.market.eq(market)] for market in markets], ignore_index=True)
    rows = []
    for market in markets:
        wide = tables['daily'].loc[tables['daily'].market.eq(market)].pivot(
            index='date', columns='method', values='net_return')
        if wide.isna().any().any():
            raise ValueError(f'{market}: selected accounts are not paired')
        for method in methods:
            gain = wide[method]-wide.original
            shuffled = wide['permuted_'+method]-wide.permuted_original
            rows.append(dict(market=market, method=method, real_gain_pp=25200*gain.mean(),
                permuted_gain_pp=25200*shuffled.mean(), repair_dependence_pp=25200*(gain-shuffled).mean()))
    tables['comparison'] = pd.DataFrame(rows)
    performance = tables['performance'].set_index(['market', 'method'])
    profit = tables['profit_comparison']
    profit['selected_version'] = profit.method.map(choice)
    for field in ('net_total_return', 'annual_return', 'sharpe', 'max_drawdown'):
        profit['selected_'+field] = [performance.loc[(row.market, row.method), field]
                                    for row in profit.itertuples()]
    profit['selected_gain_over_original_pp'] = 100*(profit.selected_annual_return-profit.original_annual_return)
    plan['selected_versions'] = choice
    plan['candidate_method_modules'] = dict(plan.get('method_modules', {}))
    plan['candidate_selection_files'] = dict(plan.get('selection_files', {}))
    plan['method_modules'] = {method: (
        plan.get('method_modules', {}).get(method) if choice[method] == 'candidate' else
        reference_protocol.get('plan', {}).get('method_modules', {}).get(
            method, 'factor_repair.methods.'+method)) for method in methods if method != 'condition'}
    plan['selection_files'] = {method: path for method, path in plan.get('selection_files', {}).items()
                               if choice[method] == 'candidate'}
    plan['method_update_schedule'] = {method: (
        'quarterly reference condition choice' if method == 'condition' else
        'quarterly causal refit' if choice[method] == 'candidate' else
        'original frozen reference model') for method in methods}
    plan['refit'] = 'Per-method schedules are recorded in method_update_schedule.'
    plan['limitations'] = [value for value in plan.get('limitations', [])
                           if 'final returns do not select settings' not in value]
    plan['limitations'].append('Version choice uses these six-market development returns retrospectively; '
        'this selected comparison is not independent confirmation. Candidate hyperparameters remain frozen.')
    assembly = protocol['assembly']
    assembly['candidate_cells'] = deepcopy(assembly['cells'])
    for market in markets:
        for method in list(assembly['cells'][market]):
            if choice[method] == 'reference':
                assembly['cells'][market][method] = dict(version='reference',
                    source='immutable reference snapshot', method=method)
    assembly['reference_model_details'] = {
        method: deepcopy(reference_protocol.get('fitted_models', {}).get(method, {}))
        for method in methods if choice[method] == 'reference'}
    assembly['version_selection'] = dict(
        criterion='highest equal-market mean after-cost net CAGR; reference wins exact ties',
        unit='one version per method, shared by all six markets',
        interpretation='retrospective development selection', scores=scores)
    assembly['selection'] = 'Candidate settings frozen before replay; displayed versions selected on development net CAGR.'
    return tables, protocol
