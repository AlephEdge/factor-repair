import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from plots.current_validation import plot_unified as figure


def toy_tables():
    rows=[]
    dates=['2024-01-02','2024-03-28','2026-05-28']
    for market_index,market in enumerate(figure.NAMES):
        for method_index,method in enumerate(['original',*figure.METHODS]):
            for permuted in (False,True):
                for day,date in enumerate(dates):
                    extra=(method_index-2)*.0001*(market_index+1) if method_index else 0.
                    value=.0002*(day-1)+extra*(.25 if permuted else 1.)
                    rows.append(dict(market=market,method=('permuted_' if permuted else '')+method,
                                     date=date,net_return=value,cost=.00001))
    data=pd.DataFrame(rows)
    comparisons=[]
    for market in figure.NAMES:
        wide=data[data.market.eq(market)].pivot(index='date',columns='method',values='net_return')
        for method in figure.METHODS:
            gain=wide[method]-wide.original
            permuted=wide['permuted_'+method]-wide.permuted_original
            comparisons.append(dict(market=market,method=method,real_gain_pp=gain.mean()*252*100,
                permuted_gain_pp=permuted.mean()*252*100,
                repair_dependence_pp=(gain-permuted).mean()*252*100))
    protocol=dict(plan=dict(methods=list(figure.METHODS),test=['2024-01-01','2026-05-31'],
                            permutation_seed=0),factors=[f'f{i}' for i in range(41)],complete=True)
    return data,pd.DataFrame(comparisons),protocol


class ComparisonFigureTests(unittest.TestCase):
    def test_compounds_daily_accounts_and_omits_permuted_curves(self):
        data,_,_=toy_tables()
        chosen=data.market.eq('sp500')&data.method.eq('original')
        data.loc[chosen,'net_return']=[.1,.1,.1]
        chosen=data.market.eq('sp500')&data.method.eq('condition')
        data.loc[chosen,'net_return']=[.2,0.,0.]
        data.loc[data.method.str.startswith('permuted_'),'net_return']=9.
        result=figure.cumulative_method_quarters(data,'sp500')
        self.assertAlmostEqual(result.loc['2024Q1','original'],.21)
        self.assertAlmostEqual(result.loc['2026Q2','original'],.331)
        self.assertAlmostEqual(result.loc['2026Q2','condition'],.2)
        self.assertEqual(list(result.columns),['original',*figure.METHODS])

    def test_missing_daily_date_is_rejected_across_real_and_permuted_methods(self):
        data,_,_=toy_tables()
        drop=data.market.eq('sp500')&data.method.eq('permuted_learned_repair')&data.date.eq('2024-03-28')
        with self.assertRaisesRegex(ValueError,'unpaired'):
            figure.paired_method_daily(data[~drop],'sp500')

    def test_duplicate_daily_row_is_rejected(self):
        data,_,_=toy_tables()
        with self.assertRaisesRegex(ValueError,'duplicate'):
            figure.paired_method_daily(pd.concat([data,data.iloc[[0]]]),'sp500')

    def test_signed_region_values_and_equal_market_means_keep_all_methods(self):
        _,comparison,_=toy_tables()
        groups=figure.method_comparison_groups(comparison)
        for (region,table),(expected_region,markets) in zip(groups,figure.REGIONS):
            self.assertEqual(region,expected_region)
            self.assertEqual(list(table.columns),list(figure.METHODS))
            self.assertEqual(list(table.index),[*markets,'market_mean'])
            expected=comparison[comparison.market.isin(markets)].groupby('method').repair_dependence_pp.mean()
            np.testing.assert_allclose(table.loc['market_mean'],expected.reindex(figure.METHODS))
            self.assertLess(table.loc[markets[0],'condition'],0)

    def test_missing_comparison_method_is_rejected(self):
        _,comparison,_=toy_tables()
        with self.assertRaisesRegex(ValueError,'all five methods'):
            figure.method_comparison_groups(comparison.iloc[1:])

    def test_preparation_pairs_comparison_and_uses_actual_quarter_extent(self):
        data,comparison,protocol=toy_tables()
        prepared=figure.prepare_method_figure(data,comparison,protocol)
        self.assertEqual(prepared['quarters'],[str(q) for q in pd.period_range('2024Q1','2026Q2',freq='Q')])
        self.assertTrue(prepared['partial'])
        comparison.loc[0,'repair_dependence_pp']+=1.
        with self.assertRaisesRegex(ValueError,'does not match paired daily'):
            figure.prepare_method_figure(data,comparison,protocol)

    def test_plot_keeps_all_signed_bars_and_method_colors_without_writing_files(self):
        data,comparison,protocol=toy_tables()
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'test.pdf'
            with patch('matplotlib.figure.Figure.savefig',autospec=True) as save:
                figure.plot_method_figure(data,comparison,protocol,output)
            plotted=save.call_args.args[0]
            self.assertEqual(len(plotted.axes),16)
            self.assertEqual(plotted.axes[0].get_legend_handles_labels()[1],
                ['Original reference',*[figure.METHOD_LABELS[method] for method in figure.METHODS]])
            china,united_states=plotted.axes[-2:]
            self.assertEqual(china.get_ylim(),united_states.get_ylim())
            for axis,group_count in ((china,5),(united_states,3)):
                bars=axis.containers
                self.assertEqual(len(bars),5)
                for method,container in zip(figure.METHODS,bars):
                    self.assertEqual(len(container),group_count)
                    expected=figure.matplotlib.colors.to_rgba(figure.METHOD_COLORS[method])
                    self.assertTrue(all(bar.get_facecolor()==expected for bar in container))
                self.assertTrue(any(bar.get_height()<0 for container in bars for bar in container))
            prepared=figure.prepare_method_figure(data,comparison,protocol)
            for axes,key in ((plotted.axes[-2:],'groups'),):
                for axis,(_,table) in zip(axes,prepared[key]):
                    for method,container in zip(figure.METHODS,axis.containers):
                        np.testing.assert_allclose([bar.get_height() for bar in container],table[method])
            self.assertFalse(output.exists())

    def test_new_bars_compare_final_signals_without_original_subtraction(self):
        data,comparison,protocol=toy_tables()
        prepared=figure.prepare_method_figure(data,comparison,protocol)
        groups=prepared['reliance_groups']
        for (_,table),(_,markets) in zip(groups,figure.REGIONS):
            for market in markets:
                daily=prepared['accounts'][market]
                for method in figure.METHODS:
                    expected=25200*(daily[method]-daily['permuted_'+method]).mean()
                    self.assertAlmostEqual(table.loc[market,method],expected)
            np.testing.assert_allclose(table.loc['market_mean'],table.loc[list(markets)].mean())
        # Changing the standalone A account cannot change a final-signal gap.
        accounts={market:daily.copy() for market,daily in prepared['accounts'].items()}
        for daily in accounts.values():
            daily['original']+=.01
            daily['permuted_original']-=.02
        altered=figure.signal_reliance_groups(accounts,figure.METHODS)
        for (_,before),(_,after) in zip(groups,altered):
            pd.testing.assert_frame_equal(before,after)

    def test_cli_defaults_to_five_method_exports_and_can_explicitly_use_legacy(self):
        data,comparison,protocol=toy_tables()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);results=root/'results';results.mkdir()
            data.to_csv(results/'method_daily.csv',index=False)
            comparison.to_csv(results/'method_comparison.csv',index=False)
            (results/'method_protocol.json').write_text(json.dumps(protocol))
            pd.DataFrame([dict(market='sp500',policy='original',date='2024-01-02',net_return=0.)]).to_csv(
                results/'daily.csv',index=False)
            with (patch.object(figure,'ROOT',root),patch.object(figure,'plot_method_figure') as five,
                  patch.object(figure,'plot_legacy_figure') as legacy):
                figure.main([])
                five.assert_called_once()
                legacy.assert_not_called()
                self.assertEqual(five.call_args.args[-1],results/'main_result.pdf')
                five.reset_mock()
                figure.main(['--input',str(results/'method_daily.csv')])
                five.assert_called_once()
                figure.main(['--input',str(results/'daily.csv')])
                legacy.assert_called_once()
            self.assertFalse((results/'main_result.pdf').exists())


if __name__=='__main__':
    unittest.main()


def test_a_new_method_uses_its_own_name_and_existing_color_slot(tmp_path):
    data,comparison,protocol=toy_tables()
    data['method']=data.method.replace({'error_correction':'new_repair','permuted_error_correction':'permuted_new_repair'})
    comparison['method']=comparison.method.replace({'error_correction':'new_repair'})
    protocol['plan']['methods']=['new_repair' if name=='error_correction' else name for name in figure.METHODS]
    protocol['plan']['method_labels']={'new_repair':'New direction'}
    prepared=figure.prepare_method_figure(data,comparison,protocol)
    assert prepared['methods'][1]=='new_repair'
    with patch('matplotlib.figure.Figure.savefig',autospec=True) as save:
        figure.plot_method_figure(data,comparison,protocol,tmp_path/'test.pdf')
    plotted=save.call_args.args[0]
    assert plotted.axes[0].get_legend_handles_labels()[1][2]=='New direction'
    orange=figure.matplotlib.colors.to_rgba(figure.METHOD_COLORS['error_correction'])
    assert plotted.axes[-1].containers[1][0].get_facecolor()==orange
