"""Version choice is global by method, with complete losing trials retained."""
import numpy as np
import pandas as pd

from scripts.export_profit_refinement import assemble
from scripts.select_profit_versions import retain_best_versions
from tests.test_profit_exports import mock_records


def set_return(tables, method, market, value):
    for name, ratio in ((method, 1.), ('permuted_'+method, .7)):
        mask = tables['daily'].method.eq(name)&tables['daily'].market.eq(market)
        tables['daily'].loc[mask, 'net_return'] = value*ratio
        count = int(mask.sum())
        row = tables['performance'].method.eq(name)&tables['performance'].market.eq(market)
        total = (1+value*ratio)**count-1
        tables['performance'].loc[row, ['net_total_return','annual_return']] = [total,(1+total)**(252/count)-1]


def test_keep_one_version_for_all_markets_and_preserve_the_losing_trial():
    reference, ref_protocol, cells, plan = mock_records()
    for index, market in enumerate(plan['markets']):
        for method in plan['methods']:
            set_return(reference, method, market, .001)
        for method in ('payoff_calibration','learned_repair'):
            value = .0001 if method == 'payoff_calibration' and index == 0 else .002
            set_return(cells[(market,method)],method,market,value)
        for method in ('measurement_recovery','decision_focused'):
            set_return(cells[(market,method)],method,market,.0001)
    candidate, protocol = assemble(reference,ref_protocol,cells,plan)
    selected, protocol = retain_best_versions(candidate,protocol,reference,ref_protocol)
    chosen = protocol['plan']['selected_versions']
    assert chosen == {'condition':'reference','payoff_calibration':'candidate',
        'measurement_recovery':'reference','learned_repair':'candidate','decision_focused':'reference'}
    for method, version in chosen.items():
        for name in ('daily','performance','prediction'):
            expected = candidate if version == 'candidate' else reference
            names = [method,'permuted_'+method]
            a = selected[name][selected[name].method.isin(names)].reset_index(drop=True)
            b = expected[name][expected[name].method.isin(names)].reset_index(drop=True)
            pd.testing.assert_frame_equal(a,b)
    # sp500 keeps its weaker candidate because selection is global by method.
    assert selected['profit_comparison'].query("market=='sp500' and method=='payoff_calibration'").selected_version.iloc[0]=='candidate'
    profits = selected['profit_comparison'].query("method=='measurement_recovery'")
    np.testing.assert_allclose(profits.selected_annual_return,profits.reference_annual_return)
    assert (profits.annual_gain_over_reference_pp < 0).all()
    assert 'candidate_cells' in protocol['assembly']
    assert 'retrospective' in protocol['assembly']['version_selection']['interpretation']
    assert protocol['plan']['method_modules']['measurement_recovery'].endswith('.measurement_recovery')
    assert 'measurement_recovery' not in protocol['plan']['selection_files']


def test_selected_diagnostics_are_recomputed_from_the_selected_daily_accounts():
    reference, ref_protocol, cells, plan = mock_records()
    tables, protocol = assemble(reference,ref_protocol,cells,plan)
    selected, _ = retain_best_versions(tables,protocol,reference,ref_protocol)
    for market in plan['markets']:
        wide = selected['daily'][selected['daily'].market.eq(market)].pivot(index='date',columns='method',values='net_return')
        for method in plan['methods']:
            gain=wide[method]-wide.original
            shuffled=wide['permuted_'+method]-wide.permuted_original
            row=selected['comparison'].query('market==@market and method==@method').iloc[0]
            np.testing.assert_allclose(row.repair_dependence_pp,25200*(gain-shuffled).mean())
