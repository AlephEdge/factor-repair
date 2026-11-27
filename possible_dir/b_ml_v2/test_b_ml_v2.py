import unittest
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from factor_repair.expressions import evaluate
import raw_features as rf
import style_model as sm


def synthetic_table(days=800, persistence=0.98, seed=0):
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
        tables.append(sm.market_table(m, d, spreads[m], state, short, cross[m], d[300]))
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


class TimingTests(unittest.TestCase):
    def test_features_lag_two_days_and_targets_look_21_days_ahead(self):
        table, dates, spreads = synthetic_table(days=400)
        m = table[table.market == 'sp500'].reset_index(drop=True)
        s = spreads['sp500'].liq1.to_numpy()
        for t in [30, 150, 300]:
            self.assertAlmostEqual(m.liq1_sum1[t], s[t - sm.LABEL_LAG])
            self.assertAlmostEqual(m.liq1_sum5[t], s[t - sm.LABEL_LAG - 4:t - sm.LABEL_LAG + 1].sum())
            self.assertAlmostEqual(m.y_liq1[t], s[t:t + sm.HORIZON].mean())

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
