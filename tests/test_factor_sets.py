import unittest

import numpy as np
import pandas as pd

from factor_repair.factor_sets import QLIB_FORMULAS, qlib_simple_factors


class FactorSetTests(unittest.TestCase):
    def test_source_formulas_and_price_std_direction(self):
        close = pd.DataFrame({"S": np.arange(10., 40.)})
        raw = qlib_simple_factors(close - 1, close + 2, close - 3, close)
        self.assertEqual(set(raw), set(QLIB_FORMULAS))
        self.assertEqual(len(raw), 18)
        expected = {
            "KMID": 1/38, "KLEN": 5/38, "KMID2": 1/(5+1e-12),
            "KUP": 2/38, "KUP2": 2/(5+1e-12), "KLOW": 2/38,
            "KLOW2": 2/(5+1e-12), "KSFT": 1/38, "KSFT2": 1/(5+1e-12),
        }
        for name, value in expected.items():
            self.assertAlmostEqual(raw[name].iloc[-1, 0], value)
        for window in [5, 10, 20]:
            prices = np.arange(40-window, 40, dtype=float)
            self.assertAlmostEqual(raw[f"ROC{window}"].iloc[-1, 0], (39-window)/39)
            self.assertAlmostEqual(raw[f"MA{window}"].iloc[-1, 0], prices.mean()/39)
            self.assertAlmostEqual(raw[f"STD{window}"].iloc[-1, 0], prices.std(ddof=1)/39)


if __name__ == "__main__":
    unittest.main()
