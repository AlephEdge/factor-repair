# Reproducing the paper estimates

Run these commands from the repository root. The first verifies the main estimates and prints the two main comparisons. The second also exports the recalculated tables. Both use only the Python standard library and run offline.

```sh
python scripts/reproduce.py
python scripts/reproduce.py --output build/tables
```

The two comparisons in the [paper](../paper/factor-repair.pdf) use **separate archived runs**. The 46-month NAVs and the corresponding date slice of the full-period returns share the same order dates, but their returns differ. The largest difference in cumulative return is −2.2785 percentage points for Tail Folding in the Nasdaq 100, measured as the 46-month archive minus the full-period slice. The saved account aggregates alone cannot establish the source of every difference. The script retains both records and exports all 36 differences.

## Full-period returns

The six files in [full_period/](full_period/) contain 9,280 order dates across the indices. Each row gives one index's daily net return for Original and each of five repairs as a fraction. For example, 0.01 means 1%. The accounts start on January 2, 2020, except for the STAR 50 on July 24, 2020. The last order is on May 28, 2026 and settles on May 29.

Each method's daily figure already averages its 41 independent factor accounts after fees. For each index, compound these returns as `100 × (product of (1 + r) − 1)`. Then average the six cumulative percentages with equal weights. [full_period_table.csv](full_period_table.csv) records the 42 printed values, including the means, to two decimals for verification.

The daily files combine two archived experiments by market and order date. The first supplied Original, Single, Multiscale, Fold and Peer. A matched capping experiment supplied Cap. The common dates, Original and Fold agreed exactly in both exports before merging.

| Release column | Paper label | Original archive and field |
| --- | --- | --- |
| `original` | Original | `full_period_comparison` · `original` |
| `single_gate` | Single | `full_period_comparison` · `gate` |
| `multiscale_gate` | Multiscale | `full_period_comparison` · `multiscale` |
| `tail_cap` | Cap | `tail_cap_comparison` · `cap` |
| `tail_fold` | Fold | `full_period_comparison` · `fold` |
| `peer_shrinkage` | Peer | `full_period_comparison` · `peer` |

## July 2022 through April 2026

[comparison_nav.csv](paper46/comparison_nav.csv) preserves the daily opening valuations used to draw the paper's cumulative-gain figure. Each account starts this window at a normalized value of one and retains the holdings it brought into July. Within an index, the return from one opening to the next belongs to the **first** opening's month. The April 30 orders settle at the May 1 US or May 6 Chinese open.

For each order month, divide the final settlement NAV by the first opening NAV and subtract one. Subtract Original's monthly return from the repair's and multiply by 100 for a difference in percentage points. The aggregate win count uses the concurrent six-index average difference in each of 46 months. The script follows the figure code's tolerance of 0.00000001 percentage points for a positive difference. Ties stay in the denominator.

| File in [paper46/](paper46/) | What it records |
| --- | --- |
| [monthly_intervals.csv](paper46/monthly_intervals.csv) | Monthly gains, months ahead and intervals for the five repairs against Original, adjusted separately over 30 index comparisons and five means. |
| [gating_intervals.csv](paper46/gating_intervals.csv) | The separate gating analysis with 18 index comparisons and three means. |
| [strength_summary.csv](paper46/strength_summary.csv) | Per-index summaries from the adjustment strength experiment. A denotes Original, B denotes Single and M6_q denotes Multiscale. Target and holding overlaps use twice the common count divided by the sum of the two list sizes. |
| [strength.csv](paper46/strength.csv) | Equal-index returns and rank correlations used in the strength figure. |
| [rank_preservation.csv](paper46/rank_preservation.csv) | Factor-level rank statistics for Cap, Fold and Peer. Each repair has 231,148 valid factor-index-days. The mean gives equal weight to factors within each index, then to indices. |
| [multiscale_coefficients.csv](paper46/multiscale_coefficients.csv) | Six quarterly liquidity and volatility coefficients per index and the fixed comparison vector. |
| [nasdaq_imax5_ranks.csv](paper46/nasdaq_imax5_ranks.csv) | Anonymized cross-sectional ranks for the September 28, 2022 Nasdaq 100 example. |

The NAVs, rank records, figure inputs and five-repair intervals come from the paper's figure archive. The per-index strength records retain the 46-month rows of the strength experiment, with one zero-strength baseline per index. The gating intervals come from the separate paired-inference archive. The standard-library command checks the monthly means and win counts against the five-repair intervals. [figures.py](../scripts/figures.py) recomputes the bootstrap intervals for both families.

## Exported tables

The optional output directory receives seven CSVs. Re-running the command replaces these files.

| Output | Contents |
| --- | --- |
| `full_period.csv` | Six cumulative net returns per index and their arithmetic means, in percent. |
| `monthly_returns.csv` | Monthly net returns in percent by index and the concurrent mean. |
| `paired.csv` | Gains in percentage points, months ahead and win percentages for all five repairs against Original and Multiscale against Single. |
| `sensitivity.csv` | Monthly gains after dropping the final month, each year segment or each index in turn. |
| `rank_summary.csv` | Mean rank correlations against Original by index and method. |
| `strength_summary.csv` | Equal-index means of returns, correlations and overlaps by adjustment strength. |
| `archive_difference.csv` | Cumulative returns over the same 46 months for each archive and their difference in percentage points. |

These checks start from saved account returns, valuations and rank summaries. Reconstructing stock-level signals, trades and holdings requires additional market data.
