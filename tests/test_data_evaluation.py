import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

from factor_repair.data import Panel, make_demo
from factor_repair.evaluation import Evaluator, metrics, daily_ic, portfolio
from support import demo_config


class DataEvaluationTests(unittest.TestCase):
    def test_fixed_metrics_cache_is_split_scoped_and_returns_copies(self):
        evaluator = Evaluator(self.panel, self.cfg)
        expression = next(iter(self.cfg.factors))
        with patch('factor_repair.evaluation.metrics', wraps=metrics) as spy:
            first = evaluator.score(expression, 'explore')
            expected = dict(first)
            first['rank_ic'] = 100
            self.assertEqual(evaluator.score(expression, 'explore'), expected)
            self.assertEqual(spy.call_count, 1)
            evaluator.score(expression, 'test')
            self.assertEqual(spy.call_count, 2)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "panel.csv"
        make_demo(cls.path, dates=160, assets=25)
        cls.cfg = demo_config()
        cls.panel = Panel.load(cls.path, cls.cfg)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_split_is_by_date_with_purged_boundaries(self):
        dates = sorted(self.panel.frame.date.unique())
        previous = None
        for part in self.panel.splits.values():
            if previous is not None:
                self.assertGreater(dates.index(part.date.min()) - dates.index(previous), self.cfg.horizon)
            previous = part.date.max()

    def test_reject_dynamic_universe_and_duplicate_keys(self):
        frame = pd.read_csv(self.path)
        for bad in [frame.iloc[1:], pd.concat([frame, frame.iloc[:1]])]:
            path = Path(self.tmp.name) / "bad.csv"
            bad.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                Panel.load(path, self.cfg)

    def test_zero_signal_is_zero_exposure(self):
        part = self.panel.splits["test"]
        result = metrics(part, np.zeros(len(part)), self.cfg)
        self.assertEqual(result["rank_ic"], 0)
        self.assertEqual(result["net_mean"], 0)
        self.assertEqual(result["turnover"], 0)

    def test_metric_definitions_distinguish_pearson_and_rank(self):
        frame = self.panel.splits['test']
        signal = frame.momentum.to_numpy()**3
        result = metrics(frame, signal, self.cfg)
        for name, rank in [('icir',False), ('rank_icir',True)]:
            values = daily_ic(frame, signal, rank=rank)
            self.assertAlmostEqual(result[name], values.mean()/values.std(ddof=1))
        returns = portfolio(frame, signal, self.cfg).net_return.to_numpy()
        self.assertAlmostEqual(result['annual_return'], np.prod(1+returns)**(252/len(returns))-1)

    def test_condition_diagnostic_uses_requested_split(self):
        ev = Evaluator(self.panel, self.cfg)
        result = ev.condition_expression("momentum", "regime", 0, "higher", "test")
        self.assertTrue(result["fulfilled"])
        self.assertGreater(result["high_rank_ic"], result["low_rank_ic"])

    def test_cross_sectional_terminal_ranks_share_a_common_scale(self):
        cfg = demo_config()
        cfg.terminal_normalization = 'cross_sectional_rank'
        evaluator = Evaluator(self.panel, cfg)
        evaluator.set_factor_directions({name: 1 for name in cfg.factors})
        env = evaluator.env('explore')
        frame = self.panel.splits['explore']
        for factor in cfg.factors:
            values = pd.Series(env[factor]).groupby(frame.date).agg(['min', 'max'])
            np.testing.assert_allclose(values['min'], -1)
            np.testing.assert_allclose(values['max'], 1)
            raw_order = frame.groupby('date')[factor].rank(method='average')
            normalized_order = pd.Series(env[factor]).groupby(frame.date).rank(
                method='average')
            np.testing.assert_allclose(raw_order, normalized_order)
        self.assertIs(evaluator.env('explore'), env)

    def test_internal_edits_are_rebuilt_from_immutable_base(self):
        cfg = demo_config()
        cfg.internal_repair_operators = ['lag1', 'mean3']
        cfg.terminal_normalization = 'cross_sectional_rank'
        panel = Panel.load(self.path, cfg)
        frame = panel.frame
        for _, part in frame.groupby('asset', sort=False):
            expected_lag = part.momentum.shift(1).fillna(part.momentum)
            expected_mean = part.momentum.rolling(3, min_periods=1).mean()
            np.testing.assert_allclose(part.IR_LAG1_momentum, expected_lag)
            np.testing.assert_allclose(part.IR_MEAN3_momentum, expected_mean)

        evaluator = Evaluator(panel, cfg)
        evaluator.set_factor_directions({'momentum': -1, 'reversal': 1})
        env = evaluator.env('explore')
        split = panel.splits['explore']
        for name in ['IR_LAG1_momentum', 'IR_MEAN3_momentum']:
            raw = split[name]
            ranks = raw.groupby(split.date).rank(method='average')
            counts = raw.groupby(split.date).transform('count')
            expected = -(2 * (ranks-1)/(counts-1)-1).fillna(0).to_numpy()
            np.testing.assert_allclose(env[name], expected)
