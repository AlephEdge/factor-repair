# From daily bars to factor rankings

The study uses 41 price and volume factors from
[Microsoft Qlib Alpha158 v0.9.7](https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/data/loader.py).
Nine describe the current price bar, three divide the open, high or low by the
close, and 29 use a five-session horizon. The US daily bars lack a consistent
volume-weighted average price, so the common set excludes `VWAP0`.
[The formula table](../protocol/formulas.csv) gives the expressions in output
order and the signs chosen on S&P 500 returns settled in 2018. The same signs
apply to all six indices.

## Input frames

Prepare one index at a time. Each input is a pandas DataFrame with the same
strictly increasing local trading sessions on the rows and the same unique
security identifiers on the columns. Preserve missing observations as `NaN`.
Keep every session in the index calendar, even when one stock did not trade.
Supply all inputs on their observation dates, before any shift.

| Input | Contents |
| --- | --- |
| `wide["open"]`, `wide["high"]`, `wide["low"]`, `wide["close"]` | Daily prices on a common adjusted basis |
| `wide["volume"]` | Daily share volume on the study's adjusted share basis |
| `membership` | Boolean index membership at each close |
| `amount` | Daily traded value in local currency, used for the liquidity history |

## Two calculations

The following example runs from the repository root with the package on
the Python path. It assumes the input frames described above.

```python
import pandas as pd
from factor_repair.alpha158 import alpha158_5day, ranked_signals

raw = alpha158_5day(wide)
print(raw["ROC5"].tail())

# Panel ranks before the replay applies its factor signs.
signals, eligible = ranked_signals(wide, membership, amount)

# For a separate analysis, apply the frozen signs here once.
signs = pd.read_csv("protocol/formulas.csv", index_col="factor")["direction_2018_sp500"]
scores, eligible = ranked_signals(wide, membership, amount, signs.to_dict())
print(scores["ROC5"].where(eligible).tail())
```

**Raw values.** `alpha158_5day` needs only the five OHLCV frames. It returns
41 frames at the close, without a trading lag. A rolling statistic needs all
five inputs. Five daily changes require six observations. `ROC5` divides the
close five sessions ago by the current close. Standard deviations use the
sample denominator. Time-series ranks average ties, and the first occurrence
of an extreme gets its one-based position. Correlations are missing when
either sample standard deviation is at most `2e-5`. The same tolerance applies
to the close for `RSQR5`.

**Order-date ranks.** For an order at open *t*, `ranked_signals` uses membership
and data through close *t − 1*. A stock must have finite, positive OHLCV,
all 41 finite factors, a 20-session mean traded value and a 20-session
sample standard deviation of daily adjusted close returns. The last condition
requires 21 closes. Within this common set, rank each factor in ascending
order with average ties and scale rank *r* among *n* stocks to
`2 * (r - 1) / (n - 1) - 1`. A lone stock scores zero. The function stores
the results as `float32` to match the historical panels. Ineligible entries
also contain zero, so always use the returned `eligible` mask.

The [replay](replay.md) reads panels that already contain lagged ranks.
It applies the signs from [the replay configuration](../configs/replay.json)
after ranking eligible names. Pass the unsigned `signals` if preparing those
columns. The panel also needs execution, valuation and style fields beyond
these factors. Opening fills at *t* and valuations at *t + 1* belong to the
account simulation.

## Data used in the study

The US bars came from archived Yahoo Finance histories with Yahoo/Tiingo,
FINSABER and Dolt supplements. All four prices were multiplied by the ratio of
adjusted close to close. Share counts were adjusted for splits where needed.
Traded value used the source close times the corresponding source volume,
before dividend adjustments. Historical S&P 500 and Nasdaq 100 membership
came from [index-constitution](https://github.com/unliftedq/index-constitution/tree/dd1604c5176176f6cf6418c2a4bab0277b51d4ff).

The Chinese bars came from the [June 9, 2026 Qlib community snapshot](https://github.com/chenditc/investment_data/releases/tag/2026-06-09)
of Tushare data. The study used the snapshot's adjusted OHLC, multiplied
volume by 100 and multiplied traded value by 1,000. The snapshot supplied
CSI 300 and CSI 1000 membership. SSE 50 membership came from BaoStock and
STAR 50 membership from exchange announcements.

The release excludes the vendor bars and historical constituent panels.
Revised source histories can change ranks and subsequent holdings. The
[factor tests](../tests/test_alpha158.py) use synthetic bars and compare
the 41 outputs with separate calculations for individual securities.
