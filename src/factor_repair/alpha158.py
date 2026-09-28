"""Complete Alpha158 families with an immutable 5-day base and local window variants."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .factor_sets import QLIB_MEANINGS, QLIB_SOURCE, qlib_simple_factors

ALPHA158_5D_MEANINGS = {
    **{k: v for k, v in QLIB_MEANINGS.items() if k in
       ['KMID', 'KLEN', 'KMID2', 'KUP', 'KUP2', 'KLOW', 'KLOW2', 'KSFT', 'KSFT2']},
    'OPEN0': '当日开盘价/收盘价', 'HIGH0': '当日最高价/收盘价',
    'LOW0': '当日最低价/收盘价', 'VWAP0': '当日成交量加权均价/收盘价',
    'ROC5': '5日前收盘价/当前收盘价', 'MA5': '5日平均收盘价/当前收盘价',
    'STD5': '5日价格样本标准差/当前收盘价',
    'BETA5': '5日价格对时间的回归斜率/当前收盘价',
    'RSQR5': '5日价格线性趋势的拟合优度', 'RESI5': '当前价格相对5日线性趋势的残差/收盘价',
    'MAX5': '5日最高价/当前收盘价', 'MIN5': '5日最低价/当前收盘价',
    'QTLU5': '5日收盘价80%分位数/当前收盘价', 'QTLD5': '5日收盘价20%分位数/当前收盘价',
    'RANK5': '当前收盘价在最近5日中的百分位排名',
    'RSV5': '当前收盘价在5日最高最低价区间的位置',
    'IMAX5': '5日最高价首次出现的位置/5（最早位置为1）',
    'IMIN5': '5日最低价首次出现的位置/5（最早位置为1）',
    'IMXD5': '5日最高价和最低价首次出现的位置差/5',
    'CORR5': '5日收盘价与log(成交量+1)的相关性',
    'CORD5': '5日价格比率与log(成交量比率+1)的相关性',
    'CNTP5': '最近5日收盘价上涨的比例', 'CNTN5': '最近5日收盘价下跌的比例',
    'CNTD5': '最近5日上涨和下跌天数的比例差',
    'SUMP5': '5日上涨价格变动占总绝对变动的比例',
    'SUMN5': '5日下跌价格变动占总绝对变动的比例',
    'SUMD5': '5日上涨与下跌价格变动之差/总绝对变动',
    'VMA5': '5日平均成交量/当前成交量', 'VSTD5': '5日成交量样本标准差/当前成交量',
    'WVMA5': '5日绝对收益率乘成交量的标准差/均值',
    'VSUMP5': '5日成交量增加占总绝对变动的比例',
    'VSUMN5': '5日成交量减少占总绝对变动的比例',
    'VSUMD5': '5日成交量增加与减少之差/总绝对变动',
}


ROLLING_FAMILIES = (
    'ROC', 'MA', 'STD', 'BETA', 'RSQR', 'RESI', 'MAX', 'MIN', 'QTLU',
    'QTLD', 'RANK', 'RSV', 'IMAX', 'IMIN', 'IMXD', 'CORR', 'CORD',
    'CNTP', 'CNTN', 'CNTD', 'SUMP', 'SUMN', 'SUMD', 'VMA', 'VSTD',
    'WVMA', 'VSUMP', 'VSUMN', 'VSUMD',
)
INTERNAL_WINDOWS = (3, 10)
INTERNAL_WINDOW_NAMES = {
    f'{family}5': [f'{family}{window}' for window in INTERNAL_WINDOWS]
    for family in ROLLING_FAMILIES
}


def alpha158_manifest() -> dict:
    return {'name': 'Alpha158 all categories, 5-day (42)', 'source': QLIB_SOURCE,
            'version': 'v0.9.7', 'selection': ALPHA158_5D_CONFIG,
            'formulas': ALPHA158_5D_FORMULAS, 'meanings': ALPHA158_5D_MEANINGS,
            'count': 42, 'full_library_count': 158,
            'internal_window_variants': INTERNAL_WINDOW_NAMES,
            'selection_criterion': 'All 9 KBar + 4 current price + 29 rolling families; rolling window=5; no performance filtering.',
            'preprocessing': 'Complete input windows; no factor forward-fill; one-session lag; eligible cross-sectional ranks [-1,1].',
            'scope': 'Complete Qlib v0.9.7 categories at a single horizon; not the multi-window 158-column benchmark.'}


def _rolling_window_factors(
        wide: dict[str, pd.DataFrame], window: int) -> dict[str, pd.DataFrame]:
    """The 29 rolling Alpha158 families at one fixed horizon."""
    close, high, low = wide['close'], wide['high'], wide['low']
    volume = wide['volume']
    eps = 1e-12
    roll = lambda value: value.rolling(window, min_periods=window)
    mean = roll(close).mean()
    centered_time = (window - 1) / 2
    time_ss = sum((centered_time - lag) ** 2 for lag in range(window))
    slope = sum((close.shift(lag) - mean) * (centered_time - lag)
                for lag in range(window)) / time_ss
    ss_y = sum((close.shift(lag) - mean).pow(2) for lag in range(window))
    r_square = (time_ss * slope.pow(2) / ss_y).mask(
        np.isclose(roll(close).std(), 0, atol=2e-5))
    out = {
        f'ROC{window}': close.shift(window) / close,
        f'MA{window}': mean / close,
        f'STD{window}': roll(close).std(ddof=1) / close,
        f'BETA{window}': slope / close,
        f'RSQR{window}': r_square,
        f'RESI{window}': (close - mean - centered_time * slope) / close,
        f'MAX{window}': roll(high).max() / close,
        f'MIN{window}': roll(low).min() / close,
        f'QTLU{window}': roll(close).quantile(.8) / close,
        f'QTLD{window}': roll(close).quantile(.2) / close,
        f'RANK{window}': roll(close).rank(pct=True),
        f'RSV{window}': ((close - roll(low).min())
                         / (roll(high).max() - roll(low).min() + eps)),
    }

    def position(value, maximum):
        result = pd.DataFrame(np.nan, index=value.index, columns=value.columns)
        if len(value) >= window:
            windows = np.lib.stride_tricks.sliding_window_view(
                value.to_numpy(), window, axis=0)
            indices = ((np.argmax(windows, axis=-1) if maximum
                        else np.argmin(windows, axis=-1)) + 1)
            result.iloc[window - 1:] = np.where(
                np.isfinite(windows).all(axis=-1), indices, np.nan)
        return result

    imax, imin = position(high, True), position(low, False)
    out.update({f'IMAX{window}': imax/window, f'IMIN{window}': imin/window,
                f'IMXD{window}': (imax-imin)/window})

    def corr(left, right):
        result = roll(left).corr(right)
        constant = (np.isclose(roll(left).std(), 0, atol=2e-5)
                    | np.isclose(roll(right).std(), 0, atol=2e-5))
        return result.mask(constant)

    ratio = close / close.shift(1)
    out.update({f'CORR{window}': corr(close, np.log(volume+1)),
                f'CORD{window}': corr(ratio, np.log(volume/volume.shift(1)+1))})
    delta = close - close.shift(1)
    up = (delta > 0).astype(float).where(delta.notna())
    down = (delta < 0).astype(float).where(delta.notna())
    out.update({f'CNTP{window}': roll(up).mean(),
                f'CNTN{window}': roll(down).mean(),
                f'CNTD{window}': roll(up).mean()-roll(down).mean()})
    for change, prefix in [(delta, ''), (volume-volume.shift(1), 'V')]:
        positive, negative = roll(change.clip(lower=0)).sum(), roll((-change).clip(lower=0)).sum()
        total = roll(change.abs()).sum() + eps
        out.update({f'{prefix}SUMP{window}': positive/total,
                    f'{prefix}SUMN{window}': negative/total,
                    f'{prefix}SUMD{window}': (positive-negative)/total})
    weighted = (ratio-1).abs() * volume
    out.update({f'VMA{window}': roll(volume).mean()/(volume+eps),
                f'VSTD{window}': roll(volume).std()/(volume+eps),
                f'WVMA{window}': roll(weighted).std()/(roll(weighted).mean()+eps)})
    return out


def alpha158_5day(wide: dict[str, pd.DataFrame], include_internal_windows: bool = False) -> dict[str, pd.DataFrame]:
    """Qlib source formulas, requiring complete windows instead of partial warmup.

    VWAP must already share the OHLC adjustment/price scale. Undefined correlations
    and constant-price R-square remain missing (Qlib's 2e-5 std tolerance).
    This deterministic calculator is separate from the LLM's restricted repair DSL.
    """
    required = ['open', 'high', 'low', 'close', 'volume', 'vwap']
    missing = set(required) - wide.keys()
    if missing:
        raise ValueError(f'Complete Alpha158 requires fields: {sorted(missing)}')
    close = wide['close']
    for key in required:
        if not wide[key].index.equals(close.index) or not wide[key].columns.equals(close.columns):
            raise ValueError(f'Misaligned Alpha158 input: {key}')
    opening, high, low, volume, vwap = (wide[k] for k in ['open', 'high', 'low', 'volume', 'vwap'])
    out = {k: v for k, v in qlib_simple_factors(opening, high, low, close).items()
           if k in ALPHA158_5D_FORMULAS}
    out.update(OPEN0=opening / close, HIGH0=high / close, LOW0=low / close, VWAP0=vwap / close)
    out.update(_rolling_window_factors(wide, 5))
    if include_internal_windows:
        for window in INTERNAL_WINDOWS:
            out.update(_rolling_window_factors(wide, window))
    names = list(ALPHA158_5D_FORMULAS)
    if include_internal_windows:
        names += [name for variants in INTERNAL_WINDOW_NAMES.values() for name in variants]
    return {name: out[name].replace([np.inf, -np.inf], np.nan) for name in names}

ALPHA158_5D_CONFIG = {'kbar': {},
 'price': {'windows': [0], 'feature': ['OPEN', 'HIGH', 'LOW', 'VWAP']},
 'rolling': {'windows': [5]}}
ALPHA158_5D_FORMULAS = {'KMID': '($close-$open)/$open',
 'KLEN': '($high-$low)/$open',
 'KMID2': '($close-$open)/($high-$low+1e-12)',
 'KUP': '($high-Greater($open, $close))/$open',
 'KUP2': '($high-Greater($open, $close))/($high-$low+1e-12)',
 'KLOW': '(Less($open, $close)-$low)/$open',
 'KLOW2': '(Less($open, $close)-$low)/($high-$low+1e-12)',
 'KSFT': '(2*$close-$high-$low)/$open',
 'KSFT2': '(2*$close-$high-$low)/($high-$low+1e-12)',
 'OPEN0': '$open/$close',
 'HIGH0': '$high/$close',
 'LOW0': '$low/$close',
 'VWAP0': '$vwap/$close',
 'ROC5': 'Ref($close, 5)/$close',
 'MA5': 'Mean($close, 5)/$close',
 'STD5': 'Std($close, 5)/$close',
 'BETA5': 'Slope($close, 5)/$close',
 'RSQR5': 'Rsquare($close, 5)',
 'RESI5': 'Resi($close, 5)/$close',
 'MAX5': 'Max($high, 5)/$close',
 'MIN5': 'Min($low, 5)/$close',
 'QTLU5': 'Quantile($close, 5, 0.8)/$close',
 'QTLD5': 'Quantile($close, 5, 0.2)/$close',
 'RANK5': 'Rank($close, 5)',
 'RSV5': '($close-Min($low, 5))/(Max($high, 5)-Min($low, 5)+1e-12)',
 'IMAX5': 'IdxMax($high, 5)/5',
 'IMIN5': 'IdxMin($low, 5)/5',
 'IMXD5': '(IdxMax($high, 5)-IdxMin($low, 5))/5',
 'CORR5': 'Corr($close, Log($volume+1), 5)',
 'CORD5': 'Corr($close/Ref($close,1), Log($volume/Ref($volume, 1)+1), 5)',
 'CNTP5': 'Mean($close>Ref($close, 1), 5)',
 'CNTN5': 'Mean($close<Ref($close, 1), 5)',
 'CNTD5': 'Mean($close>Ref($close, 1), 5)-Mean($close<Ref($close, 1), 5)',
 'SUMP5': 'Sum(Greater($close-Ref($close, 1), 0), 5)/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)',
 'SUMN5': 'Sum(Greater(Ref($close, 1)-$close, 0), 5)/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)',
 'SUMD5': '(Sum(Greater($close-Ref($close, 1), 0), 5)-Sum(Greater(Ref($close, 1)-$close, 0), '
          '5))/(Sum(Abs($close-Ref($close, 1)), 5)+1e-12)',
 'VMA5': 'Mean($volume, 5)/($volume+1e-12)',
 'VSTD5': 'Std($volume, 5)/($volume+1e-12)',
 'WVMA5': 'Std(Abs($close/Ref($close, 1)-1)*$volume, 5)/(Mean(Abs($close/Ref($close, 1)-1)*$volume, '
          '5)+1e-12)',
 'VSUMP5': 'Sum(Greater($volume-Ref($volume, 1), 0), 5)/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)',
 'VSUMN5': 'Sum(Greater(Ref($volume, 1)-$volume, 0), 5)/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)',
 'VSUMD5': '(Sum(Greater($volume-Ref($volume, 1), 0), 5)-Sum(Greater(Ref($volume, 1)-$volume, 0), '
           '5))/(Sum(Abs($volume-Ref($volume, 1)), 5)+1e-12)'}
