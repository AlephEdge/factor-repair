"""Fixed, source-defined factor families. No outcome-based factor selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

QLIB_SOURCE = "https://github.com/microsoft/qlib/blob/v0.9.7/qlib/contrib/data/loader.py"
QLIB_CONFIG = {"kbar": {}, "rolling": {"windows": [5, 10, 20], "include": ["ROC", "MA", "STD"]}}
QLIB_FORMULAS = {
    "KMID": "($close-$open)/$open",
    "KLEN": "($high-$low)/$open",
    "KMID2": "($close-$open)/($high-$low+1e-12)",
    "KUP": "($high-Greater($open,$close))/$open",
    "KUP2": "($high-Greater($open,$close))/($high-$low+1e-12)",
    "KLOW": "(Less($open,$close)-$low)/$open",
    "KLOW2": "(Less($open,$close)-$low)/($high-$low+1e-12)",
    "KSFT": "(2*$close-$high-$low)/$open",
    "KSFT2": "(2*$close-$high-$low)/($high-$low+1e-12)",
    **{f"ROC{w}": f"Ref($close,{w})/$close" for w in [5, 10, 20]},
    **{f"MA{w}": f"Mean($close,{w})/$close" for w in [5, 10, 20]},
    **{f"STD{w}": f"Std($close,{w})/$close" for w in [5, 10, 20]},
}
QLIB_MEANINGS = {
    "KMID": "实体收益：(收盘-开盘)/开盘",
    "KLEN": "日内振幅：(最高-最低)/开盘",
    "KMID2": "实体占全天振幅的比例",
    "KUP": "上影线长度/开盘价",
    "KUP2": "上影线占全天振幅的比例",
    "KLOW": "下影线长度/开盘价",
    "KLOW2": "下影线占全天振幅的比例",
    "KSFT": "收盘相对日内中点的位置，以开盘价归一化",
    "KSFT2": "收盘相对日内中点的位置，以全天振幅归一化",
    **{f"ROC{w}": f"{w}日前收盘价/当前收盘价，保持 Qlib 的原始方向" for w in [5, 10, 20]},
    **{f"MA{w}": f"{w}日平均收盘价/当前收盘价" for w in [5, 10, 20]},
    **{f"STD{w}": f"{w}日收盘价格样本标准差/当前收盘价" for w in [5, 10, 20]},
}


def qlib_simple_factors(opening: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame,
                        close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Alpha158 raw definitions at bar close, before execution lag or normalization.

    Formula attribution: Microsoft Qlib, v0.9.7, MIT (see THIRD_PARTY_NOTICES.md).
    Complete windows are required; downstream warmup removal makes results independent
    of Qlib's partial-window behavior at the beginning of a series.
    """
    body = close - opening
    span = high - low
    upper = high - np.maximum(opening, close)
    lower = np.minimum(opening, close) - low
    shift = 2 * close - high - low
    out = {
        "KMID": body / opening, "KLEN": span / opening, "KMID2": body / (span + 1e-12),
        "KUP": upper / opening, "KUP2": upper / (span + 1e-12),
        "KLOW": lower / opening, "KLOW2": lower / (span + 1e-12),
        "KSFT": shift / opening, "KSFT2": shift / (span + 1e-12),
    }
    out.update({f"ROC{w}": close.shift(w) / close for w in [5, 10, 20]})
    out.update({f"MA{w}": close.rolling(w).mean() / close for w in [5, 10, 20]})
    out.update({f"STD{w}": close.rolling(w).std(ddof=1) / close for w in [5, 10, 20]})
    return out


def factor_manifest() -> dict:
    return {"name": "Alpha158 simple subset (18)", "source": QLIB_SOURCE, "version": "v0.9.7",
            "selection": QLIB_CONFIG, "formulas": QLIB_FORMULAS, "meanings": QLIB_MEANINGS,
            "selection_criterion": "full kbar block plus ROC/MA/STD at 5/10/20 days; no performance filtering",
            "preprocessing": "one-session lag; same cross-sectional rank scaling [-1,1] in both arms",
            "scope": "our predefined subset of Qlib Alpha158, not the full 158-feature benchmark"}
