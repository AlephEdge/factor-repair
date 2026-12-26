# Factor Repair

<a href="paper/factor-repair.pdf"><img align="right" width="218" src="paper/preview.png" alt="Read the first page and open the full paper"></a>

**Reweighting Stock Rankings by Liquidity and Volatility**

Hao Zhang · Tairan Wang · Jiahe Xing · Fred Sun<br>
AlephEdge · December 2026

**[Read the paper (PDF, 22 pages)](paper/factor-repair.pdf)** · [BibTeX](paper/citation.bib) · [中文说明](docs/zh.md)

Two stock rankings can look almost identical and still produce very different portfolios. In our backtest, the original and reweighted rankings had a **0.976** average Spearman correlation. Their target lists shared **84%** of names, yet their portfolios held only **51%** in common.

The reason is easiest to see at the cutoff. Swapping stocks 20 and 21 changes who makes a top-20 list. A limit on daily exits can keep that change in the portfolio long after the rankings converge.

<br clear="right">

## Reproduce the main results

From the repository root, run one command with Python 3.10 or later. It uses the standard library and the included account records. No network access, API keys or market data downloads are needed.

```bash
python scripts/reproduce.py
```

Add `--output build/tables` to export seven CSV tables, including the monthly comparisons and the differences between the two historical runs. See the [data and calculation notes](results/README.md).

## What changed in the backtest?

We applied five repairs to the same 41 price and volume factors in two US and four Chinese equity indices. Each factor kept its own account. Fees, trade restrictions and factor directions stayed fixed.

| Repair | Mean monthly gain over Original | Months ahead | Rank correlation |
|:--|--:|--:|--:|
| Single-Condition Gating | +0.093 pp | 24 / 46 | 0.981 |
| **Multiscale Gating** | **+0.262 pp** | **31 / 46** | **0.976** |
| Upper-Tail Capping | +0.064 pp | 26 / 46 | 0.997 |
| Tail Folding | +0.093 pp | 28 / 46 | 0.957 |
| Peer Shrinkage | +0.053 pp | 26 / 46 | 0.975 |

Each month from July 2022 through April 2026, we computed the net return difference in percentage points (pp) within each index, then averaged the six differences. The same months informed method development.

[![Monthly gains by repair and index, including adjusted confidence intervals](paper/monthly-gains.png)](results/paper46/monthly_intervals.csv)

*Figure 3. Marks show average monthly gains. Bars show 95% intervals from three-month block resampling, adjusted separately for the 30 index comparisons and five means.*

Multiscale Gating had the largest mean gain. Its gains were close to zero in the S&P 500 and STAR 50. A rule using only 20-day liquidity and volatility earned nearly as much as the rule using 5-, 20- and 60-day measures together.

The [full-period table](results/full_period_table.csv) covers 2020 through May 2026 and reports **cumulative** net returns. The paper uses separate archived runs for this table and the 46-month comparison. [The archive notes](results/README.md) explain how to measure their differences. The [prospective protocol](protocol/README.md) describes a future evaluation.

## Run the research code

Use a virtual environment in a local copy of the repository.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install ".[figures,replay,test]"
python scripts/demo.py
python scripts/replay.py --check-inputs
python scripts/figures.py
python -m pytest -q
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

| Interested in | Start here |
|:--|:--|
| Following the first trade | [Synthetic example](scripts/demo.py) with 30 simulated stocks, all 41 factors and fixed Nasdaq 100 gate inputs |
| Computing signals | [Factor guide](docs/factors.md) and [formulas with 2018 signs](protocol/formulas.csv) |
| How repairs work | [Liquidity and volatility gates](src/factor_repair/gating.py), [thresholds and peer shrinkage](src/factor_repair/repairs.py), [order execution](src/factor_repair/execution.py) |
| Rebuilding figures | [Figure script](scripts/figures.py) regenerates six figures and verifies both sets of bootstrap intervals in `build/figures/` |
| Replaying portfolios | [Replay guide](docs/replay.md) for the later unified backtest with your own security-level inputs |

The release includes aggregate research outputs and shadow-account evidence. Vendor prices and historical security-level panels are excluded. The later unified replay can differ from the paper's archived accounts.

## Citation and rights

Hao Zhang, Tairan Wang, Jiahe Xing and Fred Sun (2026). *[Factor Repair: Reweighting Stock Rankings by Liquidity and Volatility](paper/factor-repair.pdf).* AlephEdge. [BibTeX](paper/citation.bib) · [Citation metadata](CITATION.cff)

The first three authors contributed equally. For correspondence and reuse requests, contact [Fred Sun](mailto:fred@alephedge.com).

All rights reserved in the original work. See the [rights notice](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md) for the Qlib terms.
