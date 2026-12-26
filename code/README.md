# Reproducing Factor Repair

Run from the repository root in a Python 3.11 environment.

```sh
python -m pip install -r code/requirements.txt
python code/reproduce.py
```

After installation the script runs offline. It writes CSV files in `code/output/tables/` and PDFs in `code/output/figures/`. File numbers match the [paper](../paper/factor-repair.pdf). Use `--output PATH` to choose another directory. Repeating a run replaces its outputs.

**Check against Table 2.** From July 2022 through April 2026, Multiscale gained 0.262 percentage points per month over Original on average. It led in 31 of 46 months. For each month we average the paired gains across the six indices before counting wins.

## How the results are built

| Paper | Inputs and calculation |
| --- | --- |
| Table 1 | [Score transformations](factor_repair/replay.py) implement the five rules alongside Original. |
| Tables 2–6 | [Daily portfolio valuations and strength summaries](data/paper46/) give monthly gains, rank agreement, sensitivity and block intervals. An open-to-open return belongs to the order month, even when the next open falls in a new month. |
| Table 7 | Compound [daily net returns](data/full_period.csv) within each index, then average the six cumulative returns. Each daily return already averages 41 factor accounts after costs. |
| Tables 8–13 | [Monthly controls and quarterly spread averages](data/controls/) give window contributions, timing and persistence. One fixed-budget comparison uses the archived paired difference. Table 11 uses 15 complete quarters. |
| Tables 14–16 | [Daily portfolio returns, turnover and fees](data/risk/daily_accounts.csv) give risk and cost estimates. Table 16 uses compounded monthly benchmark returns and three-lag Bartlett HAC intervals. |
| Tables 17–18 | Table 17 reports [archived aggregates](data/risk/capacity.csv) for a portfolio of 100 million in local currency. Table 18 combines terminal stale-price fractions with portfolio wealth to estimate the effect of a full write-down. |
| Tables 19–22 | [Factor-level rank summaries](data/paper46/rank_preservation.csv) cover 231,148 valid factor-index-days per repair. The means weight factors equally within an index, then indices equally. |
| Figures 1–6 | [Figure code](factor_repair/figures.py) draws the trading timeline, strength curves, monthly intervals, wealth differences, coefficients and an anonymized ranking example. |

Returns in the daily records are fractions. Output suffixes `pct`, `pp` and `bp` denote percent, percentage points and basis points. The code repeats the seeded block bootstrap with 50,000 draws for monthly returns and 10,000 for quarterly persistence. It checks the intervals against the saved estimates.

**Two account histories.** The 46-month comparison and the full-period account in Table 7 came from separate runs. Their order dates match over the common window. Their returns differ by up to 2.2785 percentage points cumulatively for Nasdaq 100 Tail Folding. The saved accounts do not establish the cause. [The calculation](factor_repair/results.py) preserves both series and writes all 36 comparisons to `code/output/archive_difference.csv`.

## Stock-level replay

This optional run uses your own adjusted prices, volumes and constituent history. It keeps the [2018 factor signs](data/replay.json) and [shadow portfolio returns](data/gates/) fixed. Single uses the two preceding quarters. Multiscale uses 126 sessions through the second session before the order, with zero spread for orders settling across quarters. The default command checks all 154 Single decisions and the Multiscale directions available from 2022 Q3.

Install `pyarrow==24.0.0` in the same environment. Prepare one index at a time using pandas DataFrames with identical, increasing local session dates and string security identifiers as columns. Cover January 2018 through May 29, 2026, retaining missing observations and the union of identifiers. STAR 50 membership starts in July 2020.

- `wide` maps `open`, `high`, `low`, `close` and `volume` to adjusted daily frames.
- `membership` is the boolean membership at each close. `amount` is daily traded value in local currency. Supply all frames on their observation dates.
- For China also pass unadjusted prices as `raw_open=raw_open, raw_close=raw_close` for opening price limits.

With those frames in memory, run this example from `code/`. [The panel builder](factor_repair/panel.py) lags features, builds the 41 unsigned ranks and writes yearly panels and daily style inputs.

```python
from factor_repair.panel import write_inputs

write_inputs("market_data", "nasdaq100", wide, membership, amount)
```

Back at the repository root, run

```sh
python code/reproduce.py --data-root code/market_data --market nasdaq100
```

The other keys are `sp500`, `csi300`, `star50`, `sse50` and `csi1000`. Omit `--market` to run all six. The script writes daily net returns and Multiscale order-size estimates to `code/output/replay/`. The replay recomputes capacity from gross fills and lagged 20-session average daily traded value (ADV). For Nasdaq 100, the local replay put 0.934% of traded value above 1% of ADV, compared with 0.927% in Table 17. Input revisions and inherited holdings can change the results.

**Execution details.** [The account](factor_repair/execution.py) breaks partial ties by identifier. With fewer than two eligible stocks or a score standard deviation below 10⁻¹², it targets cash. In that case feasible sales can exceed the usual exit quota. [Peer calibration](factor_repair/repairs.py) gives each day equal weight and takes up to 16,384 observations per six-month window, spaced evenly in identifier order within a day. STAR 50 uses Original for Cap, Fold and Peer through 2021 Q1.

**Data sources.** The study used archived Yahoo Finance histories with Tiingo, FINSABER and Dolt supplements and [historical US constituents](https://github.com/unliftedq/index-constitution/tree/dd1604c5176176f6cf6418c2a4bab0277b51d4ff). US traded value uses source close times source volume. Chinese prices and CSI membership came from the [Qlib community snapshot](https://github.com/chenditc/investment_data/releases/tag/2026-06-09) of Tushare data. The study multiplied volume by 100 and traded value by 1,000. SSE 50 membership came from BaoStock and STAR 50 membership from exchange announcements. The repository excludes vendor bars, constituent histories and security-level orders.
