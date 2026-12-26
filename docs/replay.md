# Replay the six policies on a common panel

For the paper tables, run [the offline reproduction](../scripts/reproduce.py).
The replay here answers a different question. How do the original rankings and
all five repairs perform when the same execution engine runs every account on
a later, common data panel? Source revisions, ties and inherited positions can
change daily returns. The replay keeps the historical shadow evidence fixed,
even when you provide different stock data.

## Verify the two gates without stock data

Run these commands from a checkout using Python 3.10 or newer.

```sh
python -m pip install -e '.[replay]'
python scripts/replay.py --check-inputs
```

Each [input directory](../inputs/) contains three CSV files. All return
columns use decimal units. The files describe simulated portfolios, with no
security-level prices or holdings.

| File | Information available to the replay |
| --- | --- |
| `quarterly_returns.csv` | Five continuous shadow accounts starting in 2019, or at STAR 50 inception. Net returns compound within each order quarter, excluding trades that settle in the next quarter. |
| `daily_spreads.csv` | High minus low shadow returns for liquidity and volatility at 5, 20 and 60 sessions, with order and settlement dates. Shadow history starts in 2018 or at STAR 50 inception. The 2018 observations serve as retrospective warm-up because factor directions use all of 2018. |
| `gate_checks.csv` | Archived decisions for comparison only. The single-condition choices cover all 154 market-quarters. The six unit-L1 direction columns cover the diagnostic period beginning in 2022 Q3. |

The [gate code](../src/factor_repair/gating.py) selects the best positive
average gain over Original in the two preceding quarters for Single. If either
quarter is unavailable or no gain is positive, it keeps Original. For
Multiscale it zeroes spreads settling across quarters, averages 126 trading
sessions through the second session before the order, and divides by the
expanding 90th percentile of absolute rolling means after 250 valid observations.
It clips each coefficient to the interval from −1 to 1 and freezes the first
value each quarter. Dividing by the larger of one and the L1 norm bounds the
resulting stock multiplier between 0.5 and 1.5. The unit-L1 checks compare
directions only, so those reference columns never set the multiplier size.

## Replay local accounts

```sh
python scripts/replay.py --data-root data --market nasdaq100
python scripts/replay.py --data-root data --market all --output build/replay
```

The market keys are `sp500`, `nasdaq100`, `csi300`, `star50`, `sse50` and
`csi1000`. A run writes `build/replay/<market>.csv` by default. The six daily
columns are net returns in decimal units, indexed by order date. The program
carries cash and holdings between quarters, averages each policy's 41 net
returns daily, and leaves the files in `results/` untouched. Running a
large universe requires several gigabytes of free memory.

The release excludes vendor bars and constituent histories. See
[the data sources and price conventions](factors.md). Use data you have
permission to process. The supplied gates fix the evaluation calendar through
the May 28, 2026 order, which settles on May 29. Changing the date range or
studying a new market requires new shadow evidence as well.

### Prepare the inputs from your own data

Supply one market at a time using the aligned, unlagged frames in
[the factor guide](factors.md). Use the actual local index sessions from
January 2018 through May 29, 2026, including days with no trades in a given
stock. Keep the union of identifiers as columns. The STAR 50 membership
mask begins in July 2020. In China, also supply unadjusted opening and closing
prices as aligned frames for the opening-limit checks.

```python
from pathlib import Path
import pandas as pd
from factor_repair.panel import build_panel

root = Path("data/unified_2020_2026m5")
market = "nasdaq100"
panel = build_panel(wide, membership, amount, country="us")
# For China use country="cn", raw_open=raw_open, raw_close=raw_close.
folder = root / "panels" / market
folder.mkdir(parents=True, exist_ok=True)
for year, rows in panel.groupby(panel.date.dt.year):
    if year >= (2020 if market == "star50" else 2019):
        rows.to_parquet(folder / f"panel-{year}.parquet", index=False)

# Provide daily observations before any rolling average, ranking or lag.
styles = root / "styles"
styles.mkdir(parents=True, exist_ok=True)
keys = pd.MultiIndex.from_product(
    [wide["close"].index, wide["close"].columns], names=["date", "asset"]
)
bars = pd.DataFrame({
    "close": wide["close"].to_numpy().ravel(),
    "amount": amount.to_numpy().ravel(),
}, index=keys)
bars.reset_index().to_parquet(styles / f"{market}.parquet", index=False)
```

### Existing panel format

Under `<data-root>/unified_2020_2026m5/panels/<market>/`, one
`panel-YYYY.parquet` per year covers 2019–2026, or 2020–2026 for STAR 50.
Every day needs one row per asset, including ineligible names and positions
that cannot be sold. Use timezone-naive session timestamps and string
identifiers. The [configuration](../configs/replay.json) fixes the factor
order, directions and trading parameters.

| Required fields | Contents |
| --- | --- |
| `date`, `asset`, `feature_date`, `label_end` | Order date, stock identifier, previous session and next valuation session. |
| 41 named factors | Lagged unsigned cross-sectional ranks, stored as float32. The replay ranks eligible names with average ties and applies the 2018 factor directions once. |
| `liquidity`, `volatility` | Lagged 20-session ranks of mean traded value and sample standard deviation of close returns, scaled to [−1, 1]. |
| `eligible`, `can_buy`, `can_sell` | Boolean membership and feature eligibility, then separate opening execution masks. |
| `mark_return` | Decimal adjusted opening return to the next opening mark. A carried price can value a position but cannot authorize a fill. |

Multiscale needs raw style inputs beyond the panel. The compact
`styles/<market>.parquet` shown above takes precedence. Without that file
the [reader](../src/factor_repair/panel.py) accepts the original research
layout. The benchmark calendar comes from the `date` column of
`unified_2020_2026m5/bars/<benchmark>.parquet`. US stock files alongside it
use `<asset>.parquet` with `date`, `Close`, `Adj Close` and `Volume`.
China uses `vendor/qlib-cn-community-20260609/extracted/` under the data
root, with `calendars/day.txt` and `features/<code>/{close,amount}.day.bin`.

## Execution and calibration

For each factor, [the account](../src/factor_repair/execution.py) targets
the highest-scoring 20% of nominal index size. Stable sorting breaks ties in
asset-identifier order. Each day at most 10% of target names, rounded up,
can be voluntarily dropped. Membership exits and position resizing are
separate. Buys cost 5 basis points and sales cost 15. The China opening-limit
proxy uses regular board and date rules. It cannot reconstruct historical
special treatment, auction queues or every suspension. Missing US opens
block fills, and some delisting recoveries remain unknown.

At each quarter boundary, [the calibration](../src/factor_repair/repairs.py)
uses the preceding six months of factor scores to estimate shared components.
Only returns settled before the boundary enter the candidate account comparisons.
Caps and folds each try five thresholds plus the original score. Two coordinate
passes accept improvements in aggregate wealth only when the individual factor
also matches or improves its original wealth over that history. Peer shrinkage
tests which contributions from up to three correlated factors to halve. These
three repairs stay at the identity through 2021 Q1 for STAR 50. They learn on
the supplied panel, while the two gates continue to use the archived evidence.

### Reference results for this implementation

[The reference file](../results/replay_reference.csv) gives full-period
cumulative net returns in percent on the original local panels. The release
was checked against the earlier unified implementation across 9,280
index sessions and six policies. Daily net returns agreed within 1e-12.
You can compare a local run against this file by compounding each column
of daily decimal returns with `100 * ((1 + returns).prod() - 1)`.

These are implementation checks for the later common replay. The paper's
[Table 7](../results/full_period_table.csv) comes from its separate archived
accounts. For example, the six-index mean for Single is 30.69% here and
30.91% in Table 7. The original study history remains available in
[the preceding revision](https://github.com/WangTairan/QuantAleph/tree/60fad5e54de1837c5e4f79937b5c66b350d66b13).
