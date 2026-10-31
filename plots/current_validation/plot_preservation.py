"""Draw panels measuring preservation of the original A ranks.

This module only validates summaries and returns a figure. It never computes
return-based metrics or writes an output file.
"""
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'quantaleph-matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(tempfile.gettempdir()) / 'quantaleph-cache'))

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import is_color_like
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


NAMES = {'sp500': 'S&P 500', 'nasdaq100': 'Nasdaq 100', 'csi300': 'CSI 300',
         'star50': 'STAR 50', 'sse50': 'SSE 50', 'csi1000': 'CSI 1000'}
REGIONS = (('China', ('csi300', 'star50', 'sse50', 'csi1000')),
           ('United States', ('sp500', 'nasdaq100')))
FACTOR_COUNT = 41


def preservation_groups(summary, methods):
    """Validate the complete summary and append an equal-market regional mean.

    A missing correlation is valid only when no factor has a defined result.
    A regional mean requires all its markets to have defined values. Optional
    ``coverage`` is a finite fraction in [0, 1]; it may describe day coverage
    and therefore need not equal the fraction of defined factors.
    """
    methods = tuple(methods)
    if (len(methods) != 5
            or any(not isinstance(method, str) or not method for method in methods)
            or len(set(methods)) != 5):
        raise ValueError('Preservation requires exactly five distinct method names')
    required = {'market', 'method', 'rank_correlation', 'valid_factor_count', 'total_factor_count'}
    if not required.issubset(summary.columns):
        raise ValueError(f'Preservation summary is missing columns: {sorted(required - set(summary.columns))}')
    if summary.duplicated(['market', 'method']).any():
        raise ValueError('Duplicate market/method preservation rows')
    expected = pd.MultiIndex.from_product([list(NAMES), methods], names=['market', 'method'])
    actual = pd.MultiIndex.from_frame(summary[['market', 'method']])
    if set(actual) != set(expected):
        raise ValueError('Preservation summary must contain all five methods for all six markets')
    columns = ['rank_correlation', 'valid_factor_count', 'total_factor_count']
    if 'coverage' in summary:
        columns.append('coverage')
    numeric = summary.set_index(['market', 'method']).reindex(expected)[columns].apply(
        pd.to_numeric, errors='raise')
    counts = numeric[['valid_factor_count', 'total_factor_count']].to_numpy(dtype=float)
    if not np.isfinite(counts).all() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError('Factor coverage counts must be finite integers')
    valid = numeric.valid_factor_count.to_numpy(dtype=float)
    total = numeric.total_factor_count.to_numpy(dtype=float)
    if (total != FACTOR_COUNT).any() or (valid < 0).any() or (valid > total).any():
        raise ValueError('Factor coverage requires total_factor_count=41 and valid_factor_count in [0, 41]')
    values = numeric.rank_correlation.to_numpy(dtype=float)
    if np.isinf(values).any() or (np.isfinite(values) & ((values < -1) | (values > 1))).any():
        raise ValueError('Rank correlations must lie in [-1, 1]; infinity is invalid')
    if not np.array_equal(np.isnan(values), valid == 0):
        raise ValueError('Undefined rank correlation must be NaN exactly when valid_factor_count is zero')
    if 'coverage' in numeric:
        coverage = numeric.coverage.to_numpy(dtype=float)
        if not np.isfinite(coverage).all() or ((coverage < 0) | (coverage > 1)).any():
            raise ValueError('Coverage must be a finite fraction in [0, 1]')
    groups = []
    for region, markets in REGIONS:
        table = numeric.rank_correlation.unstack('method').loc[list(markets), list(methods)].copy()
        table.loc['market_mean'] = table.mean(axis=0, skipna=False)
        groups.append((region, table))
    return groups


def draw_preservation_panels(summary, methods, labels, colors, axes):
    """Draw signed F-versus-A correlations on two supplied axes; return groups.

    ``summary`` contains one row for every market/method pair, where each
    correlation first averages eligible daily cross-sectional Spearman
    correlations within factor, then gives each defined factor equal weight.
    The caller supplies China and US axes, plus the main figure's method labels
    and colors. No figure is created and no figure-level layout is changed.
    """
    methods = tuple(methods)
    groups = preservation_groups(summary, methods)
    if any(method not in labels or not isinstance(labels[method], str) or not labels[method]
           for method in methods):
        raise ValueError('Every method must have a nonempty display label')
    if any(method not in colors or not is_color_like(colors[method]) for method in methods):
        raise ValueError('Every method must have a valid display color')
    axes = tuple(axes)
    if (len(axes) != 2 or any(not isinstance(axis, Axes) for axis in axes)
            or axes[0] is axes[1] or axes[0].figure is not axes[1].figure):
        raise ValueError('Preservation requires two distinct axes in the same figure')
    all_values = np.concatenate([table.to_numpy(dtype=float).ravel() for _, table in groups])
    finite_values = all_values[np.isfinite(all_values)]
    minimum = min(0., float(finite_values.min())) if len(finite_values) else 0.
    lower = minimum - .09 if minimum < 0 else 0.
    upper = 1.08

    for ax, (region, table) in zip(axes, groups):
        centers = np.arange(len(table))
        width = .145
        ax.axvspan(len(table) - 1.5, len(table) - .5, color='#F1F3F6', zorder=0)
        for index, method in enumerate(methods):
            values = table[method].to_numpy(dtype=float)
            positions = centers + (index - (len(methods) - 1) / 2) * width
            bars = ax.bar(positions, values, width=width * .92, color=colors[method], zorder=3)
            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.annotate(f'{value:.3f}',
                                (bar.get_x() + bar.get_width() / 2, value),
                                xytext=(0, 5 if value >= 0 else -5), textcoords='offset points',
                                ha='center', va='bottom' if value >= 0 else 'top',
                                rotation=90, fontsize=12, color='#27313F')
                else:
                    ax.annotate('N/A', (bar.get_x() + bar.get_width() / 2, 0),
                                xytext=(0, 5), textcoords='offset points',
                                ha='center', va='bottom', rotation=90, fontsize=11,
                                color=colors[method])
        ax.set_xticks(centers, [NAMES.get(market, 'Equal-market\nmean') for market in table.index],
                      fontsize=15)
        ax.set_xlim(-.55, len(table) - .45)
        ax.set_ylim(lower, upper)
        ax.axhline(0, color='#596574', lw=1)
        ax.axhline(1, color='#596574', ls='--', lw=1.2, zorder=2)
        ax.grid(axis='y', alpha=.22, zorder=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', labelsize=13)
        ax.set_title(region, loc='left', fontsize=22, fontweight='bold', pad=20)
    axes[0].set_ylabel('Spearman rank correlation of final F with original oriented A',
                       fontsize=15, labelpad=12)
    return groups


def build_preservation_figure(summary, methods, labels, colors):
    """Return an optional standalone landscape view using the shared panels."""
    methods = tuple(methods)
    fig, axes = plt.subplots(1, 2, figsize=(24, 11), facecolor='white', sharey=True,
                             gridspec_kw={'width_ratios': (5, 3), 'wspace': .15})
    try:
        draw_preservation_panels(summary, methods, labels, colors, axes)
    except Exception:
        plt.close(fig)
        raise
    fig.suptitle('Preservation of the original A signal', fontsize=29, fontweight='bold', y=.965)
    fig.text(.5, .91, 'Cross-sectional rank correlation on each eligible date · all 41 factors',
             ha='center', fontsize=17, color='#485364')
    fig.legend(handles=[Patch(facecolor=colors[method], label=labels[method]) for method in methods],
               loc='upper center', bbox_to_anchor=(.5, .875), ncol=5, frameon=False,
               fontsize=14, columnspacing=2.0, handlelength=1.8)
    fig.text(.5, .075,
             'Measures preservation, not improvement or profitability; unchanged A scores 1 (dashed line).\n'
             'Average eligible days within factor, then factors equally, then markets equally; '
             'undefined constant cases excluded; region means require all markets (otherwise N/A).',
             ha='center', va='center', fontsize=13, color='#485364', linespacing=1.6)
    fig.subplots_adjust(left=.07, right=.985, top=.77, bottom=.18)
    return fig
