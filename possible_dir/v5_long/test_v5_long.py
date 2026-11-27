import unittest
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from factor_repair.expressions import evaluate
import importlib.util
from pathlib import Path


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Loaded under unique names: other possible_dir folders have their own raw_features.py and
# style_model.py, and a root pytest run imports all of them into one session.
rfl = _load('v5_long_raw_features', 'raw_features.py')
sm = _load('v5_long_style_model', 'style_model.py')
mo = _load('v5_long_momentum', 'momentum.py')

rf = rfl.v2raw           # b_ml_v2's raw_features, imported read-only
dp = rfl.dp              # v3_dis's dispersion helpers, imported read-only


def synthetic_table(days=800, persistence=0.98, seed=0, horizon=sm.HORIZON):
    """Two US markets whose six style spreads are persistent, so trailing sums predict them."""
    rng = np.random.default_rng(seed)
    dates = {m: pd.bdate_range('2018-01-01', periods=days) for m in ['sp500', 'nasdaq100']}
    spreads = {}
    for m, d in dates.items():
        level = np.zeros((days, len(sm.DIMS)))
        for t in range(1, days):
            level[t] = persistence * level[t - 1] + rng.normal(0, .0005, len(sm.DIMS))
        spreads[m] = pd.DataFrame(level + rng.normal(0, .002, level.shape), index=d, columns=sm.DIMS)
    cross = sm.cross_market(spreads, dates)
    tables = []
    for m, d in dates.items():
        state = pd.DataFrame(rng.normal(size=(days, len(sm.STATE_COLUMNS))), index=d, columns=sm.STATE_COLUMNS)
        short = pd.DataFrame(rng.normal(size=(days, len(sm.MARKET_FEATURES))), index=d, columns=sm.MARKET_FEATURES)
        tables.append(sm.market_table(m, d, spreads[m], state, short, cross[m], d[300], horizon))
    return pd.concat(tables, ignore_index=True), dates, spreads


class RawFeatureTests(unittest.TestCase):
    def test_short_term_ranks_use_yesterday_and_rank_only_eligible_stocks(self):
        dates = pd.bdate_range('2020-01-01', periods=30)
        rng = np.random.default_rng(0)
        close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, .02, (30, 4)), axis=0)), index=dates, columns=list('abcd'))
        amount = pd.DataFrame(rng.uniform(1, 9, (30, 4)), index=dates, columns=list('abcd'))
        eligible = pd.DataFrame(True, index=dates, columns=list('abcd'))
        eligible.loc[dates[25], 'd'] = False
        ranks = rf.stock_ranks(close, amount, eligible)
        t = dates[25]
        expected = rf.cross_rank(close.pct_change().abs().shift(1), eligible).loc[t]
        pd.testing.assert_series_equal(ranks['vol1'].loc[t], expected)
        # liq5 on day t is the mean amount of days t-5..t-1, ranked among a, b, c only.
        mean5 = amount.iloc[20:25].mean()
        order = mean5[['a', 'b', 'c']].rank()
        np.testing.assert_allclose(ranks['liq5'].loc[t, ['a', 'b', 'c']], 2 * (order - 1) / 2 - 1)
        self.assertEqual(ranks['liq5'].loc[t, 'd'], 0)


class LongFeatureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.dates = pd.bdate_range('2018-01-01', periods=420)
        cols = [f'S{i}' for i in range(9)]
        self.close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, .02, (420, 9)), axis=0)), index=self.dates, columns=cols)
        self.amount = pd.DataFrame(np.exp(rng.normal(10, 1, (420, 9))), index=self.dates, columns=cols)
        self.eligible = pd.DataFrame(rng.random((420, 9)) > .1, index=self.dates, columns=cols)

    def test_60_day_ranks_use_yesterday_and_rank_only_eligible_stocks(self):
        t = 300
        chars = rfl.characteristics(self.close, self.amount)
        ranks = rfl.stock_ranks(chars, self.eligible)
        mean60 = self.amount.iloc[t - 60:t].mean()                      # days t-60 .. t-1
        pd.testing.assert_series_equal(chars['liq60'].iloc[t], mean60, check_names=False)
        expected = rf.cross_rank(self.close.pct_change().rolling(60).std().shift(1), self.eligible).iloc[t]
        pd.testing.assert_series_equal(ranks['vol60'].iloc[t], expected, check_names=False)
        self.assertTrue((ranks['liq60'].iloc[t][~self.eligible.iloc[t]] == 0).all())

    def test_levels_use_only_data_through_yesterday(self):
        t = 400
        before = rfl.market_levels(rfl.characteristics(self.close, self.amount), self.eligible)
        close, amount = self.close.copy(), self.amount.copy()
        close.iloc[t:] *= 3.0
        amount.iloc[t:] *= 0.1
        after = rfl.market_levels(rfl.characteristics(close, amount), self.eligible)
        pd.testing.assert_frame_equal(before.iloc[:t + 1], after.iloc[:t + 1])
        self.assertTrue(np.isfinite(before.iloc[t]).all())
        self.assertEqual(list(before.columns), rfl.LEVELS)


class MomentumRuleTests(unittest.TestCase):
    def table(self, n=600, seed=7):
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range('2019-01-01', periods=n)
        parts = []
        for m in ['sp500', 'csi300']:
            part = pd.DataFrame({'market': m, 'date': dates})
            for k in mo.DIMS:
                part[f'base_{k}'] = np.cumsum(rng.normal(0, 1e-5, n)) + rng.normal(0, 2e-5, n)
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    def test_weights_are_scaled_momentum_from_the_past_only(self):
        t = self.table()
        W = mo.momentum_weights(t)
        self.assertTrue((np.abs(W) <= 1).all())
        self.assertTrue((W[:mo.HISTORY - 1] == 0).all())               # no scale yet: no bet
        row = 400
        hist = t[f'base_{mo.DIMS[2]}'].iloc[:row + 1].abs()
        expected = np.clip(t[f'base_{mo.DIMS[2]}'].iloc[row] / hist.quantile(mo.QUANTILE), -1, 1)
        self.assertAlmostEqual(W[row, 2], expected)
        changed = t.copy()
        changed.loc[450:599, [f'base_{k}' for k in mo.DIMS]] = 1.0      # sp500's future only
        np.testing.assert_allclose(mo.momentum_weights(changed)[:450], W[:450])

    def test_m2_keeps_only_liq20_and_vol20(self):
        W = mo.momentum_weights(self.table())
        M2 = mo.keep_only(W, ['liq20', 'vol20'])
        keep = [mo.DIMS.index('liq20'), mo.DIMS.index('vol20')]
        np.testing.assert_allclose(M2[:, keep], W[:, keep])
        self.assertTrue((np.delete(M2, keep, axis=1) == 0).all())

    def test_quarterly_hold_keeps_the_first_day_weights(self):
        t = self.table()
        W = mo.momentum_weights(t)
        H = mo.hold_quarterly(t, W)
        quarters = t.date.dt.to_period('Q')
        for (_, q), idx in t.groupby(['market', quarters]).indices.items():
            np.testing.assert_allclose(H[idx], np.repeat(W[idx.min()][None], len(idx), axis=0))


class SmoothingAndStabilityTests(unittest.TestCase):
    def frame(self, w):
        out = pd.DataFrame({'market': 'sp500', 'date': pd.bdate_range('2020-01-01', periods=len(w)), 'online': True})
        for j, k in enumerate(sm.DIMS):
            out[f'w_{k}'] = w[:, j]
        return out

    def test_smoothing_uses_only_past_weights(self):
        w = np.random.default_rng(6).uniform(-1, 1, (300, len(sm.DIMS)))
        out = self.frame(w)
        changed = w.copy()
        changed[200:] = 1.0
        a = sm.smooth(out, 21)
        b = sm.smooth(self.frame(changed), 21)
        cols = [f'w_{k}' for k in sm.DIMS]
        np.testing.assert_allclose(a[cols].iloc[:200], b[cols].iloc[:200])
        self.assertTrue((a[cols].abs() <= 1).all().all())
        alpha = 2 / 22
        np.testing.assert_allclose(a[cols].iloc[1], alpha * w[1] + (1 - alpha) * w[0])
        pd.testing.assert_frame_equal(sm.smooth(out, 0), out)

    def test_stability_counts_sign_flips_and_dominant_changes(self):
        n = 252
        w = np.zeros((n, len(sm.DIMS)))
        w[:, 0] = np.where(np.arange(n) % 21 < 10, .5, -.5)              # flips about 24 times a year
        w[:, 1] = .2                                                       # never flips, never dominant
        stats = sm.stability(self.frame(w)).set_index('market')
        self.assertAlmostEqual(stats.loc['sp500', f'flips_{sm.DIMS[0]}'], 23.0)
        self.assertEqual(stats.loc['sp500', f'flips_{sm.DIMS[1]}'], 0.0)
        self.assertAlmostEqual(stats.loc['sp500', 'dominant_changes'], 23.0)


class TimingTests(unittest.TestCase):
    def test_features_lag_two_days_and_targets_look_21_days_ahead(self):
        table, dates, spreads = synthetic_table(days=400)
        m = table[table.market == 'sp500'].reset_index(drop=True)
        s = spreads['sp500'].liq60.to_numpy()
        for t in [30, 150, 300]:
            self.assertAlmostEqual(m.liq60_sum1[t], s[t - sm.LABEL_LAG])
            self.assertAlmostEqual(m.liq60_sum5[t], s[t - sm.LABEL_LAG - 4:t - sm.LABEL_LAG + 1].sum())
            self.assertAlmostEqual(m.y_liq60[t], s[t:t + sm.HORIZON].mean())

    def test_63_day_targets_and_their_purge_gap(self):
        table, dates, spreads = synthetic_table(horizon=63)
        m = table[table.market == 'sp500'].reset_index(drop=True)
        s = spreads['sp500'].vol60.to_numpy()
        self.assertAlmostEqual(m.y_vol60[100], s[100:163].mean())
        refit = [dates['sp500'][600]]
        out, log = sm.walk_forward(table, 's0', refits=refit, horizon=63)
        changed = table.copy()
        hidden = changed.pos > 600 - 64                  # 63-day targets not yet known at the refit
        changed.loc[hidden, [f'y_{k}' for k in sm.DIMS]] = 9.0
        out2, _ = sm.walk_forward(changed, 's0', refits=refit, horizon=63)
        np.testing.assert_allclose(out[[f'f_{k}' for k in sm.DIMS]].to_numpy(),
                                   out2[[f'f_{k}' for k in sm.DIMS]].to_numpy())
        self.assertEqual(log.status.iloc[0], 'fit')

    def test_cross_market_features_use_only_peers_past(self):
        table, dates, _ = synthetic_table(days=400)
        a = table[table.market == 'sp500'].reset_index(drop=True)
        b = table[table.market == 'nasdaq100'].reset_index(drop=True)
        # A US market's peer is the other US market: its own lagged 63-day sum.
        np.testing.assert_allclose(a.vol5_cross63.iloc[100:], b.vol5_sum63.iloc[100:])

    def test_forecasts_ignore_targets_inside_the_purge_window(self):
        table, dates, _ = synthetic_table()
        refit = [dates['sp500'][600]]
        out, log = sm.walk_forward(table, 's0', refits=refit)
        changed = table.copy()
        hidden = changed.pos > 600 - sm.PURGE           # targets not yet known at the refit
        changed.loc[hidden, [f'y_{k}' for k in sm.DIMS]] = 9.0
        out2, _ = sm.walk_forward(changed, 's0', refits=refit)
        np.testing.assert_allclose(out[[f'f_{k}' for k in sm.DIMS]].to_numpy(),
                                   out2[[f'f_{k}' for k in sm.DIMS]].to_numpy())
        self.assertEqual(log.status.iloc[0], 'fit')


class ModelTests(unittest.TestCase):
    def test_both_models_learn_a_planted_signal(self):
        # Targets = trailing 63-day spread (standardized) plus as much noise: true correlation ~0.7.
        table, dates, _ = synthetic_table()
        rng = np.random.default_rng(5)
        for k in sm.DIMS:
            z = (table[f'{k}_sum63'] - table[f'{k}_sum63'].mean()) / table[f'{k}_sum63'].std()
            table[f'y_{k}'] = np.where(table[f'y_{k}'].notna(), .001 * (z + rng.normal(size=len(table))), np.nan)
        refits = [dates['sp500'][600], dates['sp500'][700]]
        for kind in ['s0', 's1']:
            with self.subTest(kind=kind):
                out, log = sm.walk_forward(table, kind, refits=refits)
                rows = out[out.f_liq20.notna() & out.y_liq20.notna()]
                rho = np.mean([spearmanr(rows[f'f_{k}'], rows[f'y_{k}'])[0] for k in sm.DIMS])
                self.assertGreater(rho, .3)
                # Short hold-outs make each lambda noisy, but a real signal survives on average.
                self.assertGreater(log[[f'lambda_{k}' for k in sm.DIMS]].to_numpy().mean(), .3)

    def test_tilt_budget_and_bounds(self):
        x = np.array([[.8, -.5, .1, .9, -1., .3]])
        np.testing.assert_allclose(sm.tilt(np.zeros((1, 6)), x), [0])
        single = np.array([[0, 0, 0, -.6, 0, 0]])
        np.testing.assert_allclose(sm.tilt(single, x), [-.6 * .9])          # one dimension: g = w x
        full = np.ones((1, 6))
        np.testing.assert_allclose(sm.tilt(full, x), [x.sum() / 6])         # shared budget
        rng = np.random.default_rng(1)
        g = sm.tilt(rng.uniform(-1, 1, (500, 6)), rng.uniform(-1, 1, (500, 6)))
        self.assertTrue((np.abs(g) <= 1).all())
        # A positive liq20 weight favours liquid stocks.
        self.assertGreater(sm.tilt(np.array([[0, 0, 1, 0, 0, 0]]), np.array([[0, 0, .7, 0, 0, 0]]))[0], 0)

    def test_calibration_rejects_wrong_way_forecasts(self):
        y = np.array([1., -1., 2., -2.])
        self.assertEqual(sm.calibrate(-y, y), 0.0)
        self.assertEqual(sm.calibrate(y / 3, y), 1.0)
        self.assertAlmostEqual(sm.calibrate(2 * y, y), .5)

    def test_replay_formulas_evaluate_in_the_dsl(self):
        env = {'KMID': np.array([.8, -.5]), 'g_style': np.array([1., -.4]), 'g_KMID': np.array([.2, 1.])}
        np.testing.assert_allclose(evaluate('(KMID) * (1 + 0.5 * g_style) * (1 + 0.5 * g_KMID)', env),
                                   [.8 * 1.5 * 1.1, -.5 * .8 * 1.5])


if __name__ == '__main__':
    unittest.main()
