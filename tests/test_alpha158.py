import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.alpha158 import (ALPHA158_5D_FORMULAS,
                                    ALPHA158_5D_MEANINGS,
                                    INTERNAL_WINDOW_NAMES, alpha158_5day)


ROOT = Path(__file__).resolve().parents[1]


class Alpha158Tests(unittest.TestCase):
    def test_full_source_registry_and_single_window_projection(self):
        root = ROOT/'bib/factor_libraries/qlib-v0.9.7'
        for name, record in json.loads((root/'source.json').read_text())['files'].items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(), record['sha256'])
        tree = ast.parse((root/'loader.py').read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Alpha158DL')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'get_feature_config')
        fn.decorator_list = []
        namespace = {}
        # Execute only the reviewed, checksum-verified official formula-list builder.
        exec(compile(ast.Module(body=[fn], type_ignores=[]), 'official_loader', 'exec'), namespace)
        fields, names = namespace['get_feature_config']()
        full = json.loads((root/'Alpha158_complete_158.json').read_text())['formulas']
        self.assertEqual(dict(zip(names, fields)), full)
        self.assertEqual(len(full), 158)
        projected = {name: formula for name, formula in full.items()
                     if name.endswith('5') or not any(name.endswith(str(w)) for w in [5, 10, 20, 30, 60])}
        self.assertEqual(projected, ALPHA158_5D_FORMULAS)
        self.assertEqual(len(projected), 42)
        self.assertEqual(set(projected), set(ALPHA158_5D_MEANINGS))

    def test_all_formulas_against_independent_scalar_reference(self):
        rng = np.random.default_rng(17)
        close = pd.DataFrame(rng.uniform(20, 40, (36, 3)))
        volume = pd.DataFrame(rng.uniform(100, 1000, close.shape))
        # Explicit ties and interior missing data exercise rank/index/missing handling.
        close.iloc[12:15, 0] = 30
        close.iloc[20, 1] = np.nan
        wide = dict(close=close, open=close-.5, high=close+1, low=close-1.2,
                    volume=volume, vwap=close+.1)
        actual = alpha158_5day(wide)

        def regression(y, what):
            x = np.arange(1, len(y)+1)
            slope, intercept = np.linalg.lstsq(np.column_stack([x, np.ones(len(x))]), y, rcond=None)[0]
            fitted = slope*x + intercept
            if what == 'slope': return slope
            if what == 'residual': return y[-1]-fitted[-1]
            if np.isclose(np.std(y, ddof=1), 0, atol=2e-5): return np.nan
            return 1-np.sum((y-fitted)**2)/np.sum((y-y.mean())**2)

        def correlation(a, b, n):
            out = pd.Series(np.nan, index=a.index)
            for t in range(n-1, len(a)):
                x, y = a.iloc[t-n+1:t+1].to_numpy(), b.iloc[t-n+1:t+1].to_numpy()
                if np.isfinite(x).all() and np.isfinite(y).all() and not (
                    np.isclose(x.std(ddof=1), 0, atol=2e-5) or np.isclose(y.std(ddof=1), 0, atol=2e-5)):
                    out.iloc[t] = np.corrcoef(x, y)[0, 1]
            return out

        operators = {'Ref': lambda s, n: s.shift(n), 'Greater': np.maximum, 'Less': np.minimum,
                     'Abs': np.abs, 'Log': np.log, 'Corr': correlation,
                     'Slope': lambda s, n: s.rolling(n).apply(lambda y: regression(y, 'slope'), raw=True),
                     'Rsquare': lambda s, n: s.rolling(n).apply(lambda y: regression(y, 'r2'), raw=True),
                     'Resi': lambda s, n: s.rolling(n).apply(lambda y: regression(y, 'residual'), raw=True),
                     'IdxMax': lambda s, n: s.rolling(n).apply(lambda y: np.argmax(y)+1, raw=True),
                     'IdxMin': lambda s, n: s.rolling(n).apply(lambda y: np.argmin(y)+1, raw=True),
                     'Quantile': lambda s, n, q: s.rolling(n).quantile(q),
                     'Rank': lambda s, n: s.rolling(n).apply(
                         lambda y: (np.sum(y < y[-1])+(np.sum(y == y[-1])+1)/2)/len(y), raw=True)}
        for title, method in [('Mean','mean'),('Std','std'),('Sum','sum'),('Max','max'),('Min','min')]:
            operators[title] = lambda s, n, m=method: getattr(s.rolling(n), m)()
        for asset in close:
            env = operators | {k: v[asset] for k, v in wide.items()}
            valid = close[asset].rolling(6).count().eq(6)
            for name, formula in ALPHA158_5D_FORMULAS.items():
                expected = eval(formula.replace('$',''), {'__builtins__': {}}, env)
                # Comparison follows our declared complete-input-window policy.
                np.testing.assert_allclose(actual[name][asset][valid], expected[valid],
                                           rtol=1e-8, atol=1e-10, equal_nan=True, err_msg=name)

    def test_constant_windows_and_missing_vwap(self):
        wide = {k: pd.DataFrame({'A': [10.]*10}) for k in ['open','high','low','close','volume','vwap']}
        actual = alpha158_5day(wide)
        self.assertTrue(actual['RSQR5'].isna().all().all())
        self.assertTrue(actual['CORR5'].isna().all().all())
        self.assertTrue(actual['CORD5'].isna().all().all())
        self.assertEqual(actual['IMAX5'].iloc[-1,0], .2)
        self.assertEqual(actual['RANK5'].iloc[-1,0], .6)
        del wide['vwap']
        with self.assertRaisesRegex(ValueError, 'vwap'):
            alpha158_5day(wide)

    def test_three_and_ten_day_variants_are_same_family_internal_options(self):
        rng = np.random.default_rng(23)
        close = pd.DataFrame(rng.uniform(20, 40, (24, 2)))
        wide = dict(close=close, open=close-.4, high=close+1, low=close-1,
                    volume=pd.DataFrame(rng.uniform(100, 1000, close.shape)),
                    vwap=close+.1)
        base = alpha158_5day(wide)
        expanded = alpha158_5day(wide, include_internal_windows=True)
        self.assertEqual(len(base), 42)
        self.assertEqual(len(expanded), 100)
        self.assertEqual(len(INTERNAL_WINDOW_NAMES), 29)
        self.assertEqual(set(base), set(ALPHA158_5D_FORMULAS))
        self.assertEqual(INTERNAL_WINDOW_NAMES['ROC5'], ['ROC3', 'ROC10'])
        pd.testing.assert_frame_equal(expanded['ROC3'], close.shift(3)/close)
        pd.testing.assert_frame_equal(expanded['ROC10'], close.shift(10)/close)
        for name in base:
            pd.testing.assert_frame_equal(expanded[name], base[name])

if __name__ == '__main__':
    unittest.main()
