"""Independent checks of formula values, calendar alignment and ranking."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.alpha158 import alpha158_5day, ranked_signals


PROTOCOL = Path(__file__).resolve().parents[1] / "protocol"
FORMULAS = pd.read_csv(PROTOCOL / "formulas.csv", index_col="factor")
SIGNS = FORMULAS["direction_2018_sp500"].to_dict()


def bars():
    rng = np.random.default_rng(17)
    close = pd.DataFrame(
        rng.uniform(20, 40, (36, 3)),
        index=pd.bdate_range("2020-01-01", periods=36),
        columns=list("ABC"),
    )
    close.iloc[12:15, 0] = 30
    volume = pd.DataFrame(
        rng.uniform(100, 1000, close.shape), index=close.index, columns=close.columns
    )
    return {
        "open": close + rng.uniform(-0.5, 0.5, close.shape),
        "high": close + 1,
        "low": close - 1.2,
        "close": close,
        "volume": volume,
    }


def scalar_reference(opening, high, low, close, volume):
    """Evaluate one asset on the final day of six complete bars."""
    eps = 1e-12
    o, h, l, c, v = opening[-1], high[-1], low[-1], close[-1], volume[-1]
    y = close[1:]
    x = np.column_stack([np.arange(1, 6), np.ones(5)])
    coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
    residual = y - x @ coefficients
    highest, lowest = high[1:].max(), low[1:].min()
    imax = list(high[1:]).index(highest) + 1
    imin = list(low[1:]).index(lowest) + 1
    price_ratio = y / close[:-1]
    weighted = np.abs(price_ratio - 1) * volume[1:]
    changes = np.diff(close)
    counts = np.sign(changes)
    result = {
        "KMID": (c - o) / o,
        "KLEN": (h - l) / o,
        "KMID2": (c - o) / (h - l + eps),
        "KUP": (h - max(o, c)) / o,
        "KUP2": (h - max(o, c)) / (h - l + eps),
        "KLOW": (min(o, c) - l) / o,
        "KLOW2": (min(o, c) - l) / (h - l + eps),
        "KSFT": (2 * c - h - l) / o,
        "KSFT2": (2 * c - h - l) / (h - l + eps),
        "OPEN0": o / c,
        "HIGH0": h / c,
        "LOW0": l / c,
        "ROC5": close[0] / c,
        "MA5": y.mean() / c,
        "STD5": y.std(ddof=1) / c,
        "BETA5": coefficients[0] / c,
        "RSQR5": 1 - (residual @ residual) / np.sum((y - y.mean()) ** 2),
        "RESI5": residual[-1] / c,
        "MAX5": highest / c,
        "MIN5": lowest / c,
        "QTLU5": np.quantile(y, 0.8) / c,
        "QTLD5": np.quantile(y, 0.2) / c,
        "RANK5": (np.sum(y < c) + (np.sum(y == c) + 1) / 2) / 5,
        "RSV5": (c - lowest) / (highest - lowest + eps),
        "IMAX5": imax / 5,
        "IMIN5": imin / 5,
        "IMXD5": (imax - imin) / 5,
        "CORR5": np.corrcoef(y, np.log1p(volume[1:]))[0, 1],
        "CORD5": np.corrcoef(price_ratio, np.log1p(volume[1:] / volume[:-1]))[0, 1],
        "CNTP5": (counts > 0).mean(),
        "CNTN5": (counts < 0).mean(),
        "CNTD5": counts.mean(),
        "VMA5": volume[1:].mean() / (v + eps),
        "VSTD5": volume[1:].std(ddof=1) / (v + eps),
        "WVMA5": weighted.std(ddof=1) / (weighted.mean() + eps),
    }
    for prefix, delta in [("", changes), ("V", np.diff(volume))]:
        total = sum(abs(value) for value in delta) + eps
        result[prefix + "SUMP5"] = sum(value for value in delta if value > 0) / total
        result[prefix + "SUMN5"] = -sum(value for value in delta if value < 0) / total
        result[prefix + "SUMD5"] = sum(delta) / total
    return result


class Alpha158Tests(unittest.TestCase):
    def test_protocol_and_all_values(self):
        wide = bars()
        raw = alpha158_5day(wide)
        self.assertEqual(list(raw), FORMULAS.index.tolist())
        self.assertEqual(len(raw), 41)
        self.assertNotIn("VWAP0", raw)
        frozen = json.loads((PROTOCOL / "factor_directions.json").read_text())
        self.assertEqual(SIGNS, frozen["directions"])
        for asset in wide["close"]:
            expected = []
            for stop in range(6, len(wide["close"]) + 1):
                window = [wide[key][asset].iloc[stop - 6:stop].to_numpy()
                          for key in ("open", "high", "low", "close", "volume")]
                expected.append(scalar_reference(*window))
            for name, frame in raw.items():
                np.testing.assert_allclose(
                    frame[asset].iloc[5:], [row[name] for row in expected],
                    rtol=1e-8, atol=1e-10, err_msg=f"{asset} {name}",
                )

    def test_constants_ties_and_incomplete_windows(self):
        wide = bars()
        for values in wide.values():
            values["A"] = 10.0
        wide["close"].iloc[10, 1] = np.nan
        raw = alpha158_5day(wide)
        for name in ("RSQR5", "CORR5", "CORD5"):
            self.assertTrue(raw[name]["A"].isna().all())
        self.assertEqual(raw["IMAX5"]["A"].iloc[-1], 0.2)
        self.assertEqual(raw["RANK5"]["A"].iloc[-1], 0.6)
        self.assertTrue(raw["MA5"]["B"].iloc[10:15].isna().all())
        self.assertTrue(raw["CNTP5"]["B"].iloc[10:16].isna().all())
        self.assertEqual(raw["CNTP5"]["B"].first_valid_index(), wide["close"].index[5])
        self.assertTrue(np.isfinite(raw["CNTP5"]["B"].iloc[16]))

    def test_lag_common_eligibility_midrank_and_signs(self):
        wide = bars()
        close = wide["close"]
        amount = close * wide["volume"]
        membership = close.notna()
        membership.iloc[22, 0] = False
        membership.iloc[23, :2] = False
        wide["open"].iloc[21] = close.iloc[21] * [1.0, 1.0, 1.01]
        wide["volume"].iloc[24, 2] = 0
        amount.iloc[25, 1] = np.nan
        unsigned, eligible = ranked_signals(wide, membership, amount)
        signed, _ = ranked_signals(wide, membership, amount, SIGNS)
        self.assertFalse(eligible.iloc[:21].any().any())
        self.assertTrue(eligible.iloc[21:23].all().all())
        np.testing.assert_array_equal(eligible.iloc[23], [False, True, True])
        np.testing.assert_array_equal(eligible.iloc[24], [False, False, True])
        self.assertFalse(eligible.iloc[25, 2])
        self.assertFalse(eligible.iloc[26, 1])
        np.testing.assert_array_equal(unsigned["OPEN0"].iloc[22], [-0.5, -0.5, 1.0])
        for name, scores in signed.items():
            np.testing.assert_array_equal(scores.iloc[24], [0, 0, 0])
            np.testing.assert_array_equal(scores, unsigned[name] * SIGNS[name])

    def test_reject_missing_and_misaligned_inputs(self):
        wide = bars()
        with self.assertRaisesRegex(ValueError, "volume"):
            alpha158_5day({k: v for k, v in wide.items() if k != "volume"})
        with self.assertRaisesRegex(ValueError, "high"):
            alpha158_5day({**wide, "high": wide["high"].iloc[:, ::-1]})
        with self.assertRaisesRegex(ValueError, "increasing"):
            alpha158_5day({k: v.iloc[::-1] for k, v in wide.items()})
        with self.assertRaisesRegex(ValueError, "directions"):
            ranked_signals(wide, wide["close"].notna(), wide["volume"], {"ROC5": 1})
