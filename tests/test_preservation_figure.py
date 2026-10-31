"""Checks for the signed original-signal preservation page, without file output."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from plots.current_validation import plot_preservation as figure
from plots.current_validation.plot_unified import METHODS, METHOD_LABELS, METHOD_COLORS


def toy_summary():
    return pd.DataFrame([
        dict(market=market, method=method,
             rank_correlation=(market_index - 3) * .13 + method_index * .08,
             valid_factor_count=41 - market_index, total_factor_count=41,
             coverage=(41 - market_index) / 41)
        for market_index, market in enumerate(figure.NAMES)
        for method_index, method in enumerate(METHODS)
    ])


def test_main_pdf_integrates_preservation_in_one_large_page(tmp_path):
    import re
    import shutil
    import subprocess
    import pytest
    if not shutil.which('pdfinfo') or not shutil.which('pdftotext'):
        pytest.skip('Optional Poppler tools are needed to inspect the rendered PDF')
    from plots.current_validation.plot_unified import plot_method_figure
    from tests.test_comparison_figure import toy_tables
    daily, comparison, protocol=toy_tables()
    target=tmp_path/'main.pdf'
    plot_method_figure(daily,comparison,protocol,target,preservation=toy_summary())
    info=subprocess.check_output(['pdfinfo',str(target)],text=True)
    assert re.search(r'Pages:\s+1\b',info)
    size=re.search(r'size:\s+([\d.]+) x ([\d.]+)',info)
    assert size and float(size[2])>38*72 and float(size[1])==28*72
    text=subprocess.check_output(['pdftotext',str(target),'-'],text=True)
    for title in ('Five repair methods', 'D1: normal A vs shuffled A', 'Preservation of A'):
        assert title in text


class PreservationFigureTests(unittest.TestCase):
    def test_keeps_signed_values_all_methods_and_equal_market_means(self):
        summary = toy_summary()
        groups = figure.preservation_groups(summary, METHODS)
        self.assertEqual(len(groups), 2)
        for (region, table), (expected_region, markets) in zip(groups, figure.REGIONS):
            self.assertEqual(region, expected_region)
            self.assertEqual(list(table.columns), list(METHODS))
            self.assertEqual(list(table.index), [*markets, 'market_mean'])
            for market in markets:
                original = summary[summary.market.eq(market)].set_index('method').rank_correlation
                np.testing.assert_allclose(table.loc[market], original.reindex(METHODS))
            expected = summary[summary.market.isin(markets)].groupby('method').rank_correlation.mean()
            np.testing.assert_allclose(table.loc['market_mean'], expected.reindex(METHODS))
        self.assertLess(groups[1][1].loc['sp500', 'condition'], 0)

    def test_rejects_missing_extra_duplicate_and_invalid_method_grids(self):
        summary = toy_summary()
        for invalid in (summary.iloc[1:], pd.concat([summary, summary.iloc[[0]]]),
                        pd.concat([summary, summary.iloc[[0]].assign(market='other')])):
            with self.assertRaises(ValueError):
                figure.preservation_groups(invalid, METHODS)
        for methods in (METHODS[:-1], [METHODS[0]] * 5):
            with self.assertRaisesRegex(ValueError, 'five distinct'):
                figure.preservation_groups(summary, methods)

    def test_rejects_out_of_range_and_infinite_correlations(self):
        for value in (-1.001, 1.001, np.inf, -np.inf):
            summary = toy_summary()
            summary.loc[0, 'rank_correlation'] = value
            with self.assertRaisesRegex(ValueError, r'\[-1, 1\]'):
                figure.preservation_groups(summary, METHODS)
        summary = toy_summary()
        summary.loc[0, 'rank_correlation'] = np.nan
        with self.assertRaisesRegex(ValueError, 'valid_factor_count is zero'):
            figure.preservation_groups(summary, METHODS)

    def test_undefined_cases_are_nan_and_region_means_require_all_markets(self):
        summary = toy_summary()
        missing = summary.market.eq('sp500') & summary.method.eq('condition')
        summary.loc[missing, ['rank_correlation', 'valid_factor_count', 'coverage']] = [np.nan, 0, 0.]
        us = figure.preservation_groups(summary, METHODS)[1][1]
        self.assertTrue(np.isnan(us.loc['sp500', 'condition']))
        self.assertTrue(np.isnan(us.loc['market_mean', 'condition']))
        all_missing = summary.method.eq('condition')
        summary.loc[all_missing, ['rank_correlation', 'valid_factor_count', 'coverage']] = [np.nan, 0, 0.]
        for _, table in figure.preservation_groups(summary, METHODS):
            self.assertTrue(np.isnan(table.loc['market_mean', 'condition']))
        summary.loc[0, 'rank_correlation'] = 0.
        with self.assertRaisesRegex(ValueError, 'valid_factor_count is zero'):
            figure.preservation_groups(summary, METHODS)

    def test_requires_41_total_factors_and_fractional_optional_coverage(self):
        for column, value in (('total_factor_count', 40), ('valid_factor_count', 42),
                              ('valid_factor_count', -1), ('valid_factor_count', 1.5),
                              ('valid_factor_count', np.nan), ('total_factor_count', np.inf),
                              ('coverage', -.01), ('coverage', 1.01),
                              ('coverage', np.nan), ('coverage', np.inf)):
            summary = toy_summary()
            summary[column] = summary[column].astype(float)
            summary.loc[0, column] = value
            with self.assertRaises(ValueError):
                figure.preservation_groups(summary, METHODS)
        without_optional = toy_summary().drop(columns='coverage')
        self.assertEqual(len(figure.preservation_groups(without_optional, METHODS)), 2)
        independent_day_coverage = toy_summary().assign(coverage=.5)
        self.assertEqual(len(figure.preservation_groups(independent_day_coverage, METHODS)), 2)

    def test_returns_two_landscape_panels_with_all_signed_bars_and_no_file_writes(self):
        summary = toy_summary()
        with patch('matplotlib.figure.Figure.savefig') as save:
            plotted = figure.build_preservation_figure(summary, METHODS, METHOD_LABELS, METHOD_COLORS)
        self.addCleanup(figure.plt.close, plotted)
        save.assert_not_called()
        self.assertEqual(len(plotted.axes), 2)
        self.assertGreater(plotted.get_figwidth(), plotted.get_figheight())
        self.assertEqual(plotted.axes[0].get_ylim(), plotted.axes[1].get_ylim())
        self.assertLess(plotted.axes[0].get_ylim()[0], 0)
        for axis, (_, table), count in zip(plotted.axes, figure.preservation_groups(summary, METHODS), (5, 3)):
            self.assertEqual(len(axis.containers), 5)
            self.assertTrue(any(bar.get_height() < 0 for container in axis.containers for bar in container))
            self.assertTrue(any(np.allclose(line.get_ydata(), 1.) and line.get_linestyle() == '--'
                                for line in axis.lines))
            for method, container in zip(METHODS, axis.containers):
                self.assertEqual(len(container), count)
                np.testing.assert_allclose([bar.get_height() for bar in container], table[method])
                color = figure.matplotlib.colors.to_rgba(METHOD_COLORS[method])
                self.assertTrue(all(bar.get_facecolor() == color for bar in container))
            labels = {text.get_text() for text in axis.texts}
            self.assertTrue({f'{value:.3f}' for value in table.to_numpy().ravel()}.issubset(labels))

    def test_positive_page_has_zero_baseline_and_undefined_bars_say_na(self):
        summary = toy_summary()
        summary['rank_correlation'] = summary.rank_correlation.abs()
        missing = summary.market.eq('csi300') & summary.method.eq('condition')
        summary.loc[missing, ['rank_correlation', 'valid_factor_count', 'coverage']] = [np.nan, 0, 0.]
        plotted = figure.build_preservation_figure(summary, METHODS, METHOD_LABELS, METHOD_COLORS)
        self.addCleanup(figure.plt.close, plotted)
        for axis in plotted.axes:
            self.assertEqual(axis.get_ylim(), (0., 1.08))
        self.assertTrue(any(text.get_text() == 'N/A' for text in plotted.axes[0].texts))
        bar = plotted.axes[0].containers[0][0]
        self.assertTrue(np.isnan(bar.get_height()))

    def test_identity_and_reversed_ranks_keep_their_full_scale(self):
        summary = toy_summary()
        summary['rank_correlation'] = 1.
        summary.loc[summary.method.eq('condition'), 'rank_correlation'] = -1.
        plotted = figure.build_preservation_figure(summary, METHODS, METHOD_LABELS, METHOD_COLORS)
        self.addCleanup(figure.plt.close, plotted)
        for axis in plotted.axes:
            self.assertLess(axis.get_ylim()[0], -1.)
            self.assertTrue(all(bar.get_height() == -1. for bar in axis.containers[0]))
            for container in axis.containers[1:]:
                self.assertTrue(all(bar.get_height() == 1. for bar in container))

    def test_draw_reuses_the_supplied_axes_without_creating_a_figure(self):
        plotted, axes = figure.plt.subplots(1, 3, figsize=(24, 8))
        self.addCleanup(figure.plt.close, plotted)
        positions = [axis.get_position().bounds for axis in axes]
        before_figures = figure.plt.get_fignums()
        with (patch.object(figure.plt, 'figure', side_effect=AssertionError('new figure')),
              patch.object(figure.plt, 'subplots', side_effect=AssertionError('new subplots'))):
            groups = figure.draw_preservation_panels(
                toy_summary(), METHODS, METHOD_LABELS, METHOD_COLORS, axes[:2])
        self.assertEqual(figure.plt.get_fignums(), before_figures)
        self.assertEqual(plotted.axes, list(axes))
        self.assertEqual([axis.get_position().bounds for axis in axes], positions)
        self.assertEqual(len(axes[2].containers), 0)
        self.assertEqual(len(plotted.texts), 0)
        self.assertEqual(len(plotted.legends), 0)
        for axis, (_, table) in zip(axes, groups):
            for method, bars in zip(METHODS, axis.containers):
                np.testing.assert_allclose([bar.get_height() for bar in bars], table[method])
        self.assertEqual(axes[0].get_title(loc='left'), 'China')
        self.assertEqual(axes[1].get_title(loc='left'), 'United States')

    def test_draw_rejects_invalid_axis_pairs(self):
        plotted, axes = figure.plt.subplots(1, 2)
        self.addCleanup(figure.plt.close, plotted)
        for supplied in (axes[:1], [axes[0], axes[0]], [axes[0], None]):
            with self.assertRaisesRegex(ValueError, 'two distinct axes'):
                figure.draw_preservation_panels(
                    toy_summary(), METHODS, METHOD_LABELS, METHOD_COLORS, supplied)

    def test_requires_display_labels_and_colors_for_every_method(self):
        for labels, colors in (({}, METHOD_COLORS), (METHOD_LABELS, {}),
                               (METHOD_LABELS, dict.fromkeys(METHODS, 'not-a-color'))):
            with self.assertRaises(ValueError):
                figure.build_preservation_figure(toy_summary(), METHODS, labels, colors)


if __name__ == '__main__':
    unittest.main()
