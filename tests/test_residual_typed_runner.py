import unittest

import numpy as np
import pandas as pd

from gp_repair.residual_typed_gp import ResidualRepairProgram
from gp_repair.typed_repair_gp import GateAtom
from scripts.analysis.evaluate_residual_typed_gp import (
    MIN_RAW_PREDICTED_GAIN,
    MIN_WIN_RATE,
    RECENT_QUARTERS,
    SE_PENALTY,
    protected_atom,
    recent_residual_fitness_evaluator,
    relative_program_key,
    residual_expression,
)


class _FakeRelativeCache:
    def __init__(self):
        self.calls = []
        self.operations = pd.DataFrame({"candidate": ["liquidity_high_soft"] * 3},
                                       index=["2023Q2", "2023Q3", "2023Q4"])

    def paired_delta(self, program, historical_quarter, requested_for):
        self.calls.append((
            relative_program_key(program), historical_quarter, requested_for))
        return {"paired_delta": {
            "2023Q2": 0.001,
            "2023Q3": -0.0005,
            "2023Q4": 0.003,
        }[historical_quarter]}


class ResidualTypedRunnerTests(unittest.TestCase):
    def test_recent_score_uses_only_three_strictly_prior_quarters(self):
        cache = _FakeRelativeCache()
        evaluator, history = recent_residual_fitness_evaluator(
            cache, "2024Q1",
            ["2023Q1", "2023Q2", "2023Q3", "2023Q4"])
        program = ResidualRepairProgram("incumbent", 0.125)
        score = evaluator(program)
        values = np.asarray([0.001, -0.0005, 0.003])
        expected = values.mean() - SE_PENALTY * (
            values.std(ddof=1) / np.sqrt(RECENT_QUARTERS))
        self.assertEqual(history, ["2023Q2", "2023Q3", "2023Q4"])
        self.assertAlmostEqual(score.objective, expected)
        self.assertAlmostEqual(
            score.metrics["recent_mean_paired_delta"], values.mean())
        self.assertAlmostEqual(score.metrics["win_rate"], 2 / 3)
        self.assertEqual(
            [item[1] for item in cache.calls],
            ["2023Q2", "2023Q3", "2023Q4"])
        self.assertTrue(all(item[2] == "2024Q1" for item in cache.calls))
        self.assertLess(score.metrics["max_training_quarter_index"],
                        score.metrics["decision_quarter_index"])

    def test_identity_control_never_requests_counterfactual_labels(self):
        cache = _FakeRelativeCache()
        evaluator, _ = recent_residual_fitness_evaluator(
            cache, "2024Q1", ["2023Q2", "2023Q3", "2023Q4"])
        score = evaluator(ResidualRepairProgram.identity())
        self.assertEqual(score.objective, 0)
        self.assertTrue(score.metrics["protected_control"])
        self.assertEqual(cache.calls, [])

    def test_original_quarter_contributes_zero_without_binding_a_condition(self):
        cache = _FakeRelativeCache()
        cache.operations.loc["2023Q3", "candidate"] = "original"
        evaluator, _ = recent_residual_fitness_evaluator(
            cache, "2024Q1", ["2023Q2", "2023Q3", "2023Q4"])
        score = evaluator(ResidualRepairProgram("incumbent", 0.125))
        self.assertAlmostEqual(score.metrics["recent_mean_paired_delta"], .004 / 3)
        self.assertEqual([item[1] for item in cache.calls], ["2023Q2", "2023Q4"])

    def test_relative_expression_keeps_base_and_rebinds_current_c0(self):
        program = ResidualRepairProgram(
            "and", 0.125, GateAtom("liquidity", "higher", 0))
        low = protected_atom("volatility_low_soft")
        high = protected_atom("volatility_high_soft")
        low_expression = residual_expression(program, low, "factor_A")
        high_expression = residual_expression(program, high, "factor_A")
        self.assertNotEqual(low_expression, high_expression)
        self.assertIn("1 + 0.5 * (lt(volatility, 0))", low_expression)
        self.assertIn("1 + 0.5 * (gt(volatility, 0))", high_expression)
        self.assertEqual(low_expression.count("factor_A"), 1)

    def test_frozen_protocol_constants_are_not_soft_defaults(self):
        self.assertEqual(RECENT_QUARTERS, 3)
        self.assertEqual(SE_PENALTY, 0.5)
        self.assertEqual(MIN_RAW_PREDICTED_GAIN, 0.001)
        self.assertAlmostEqual(MIN_WIN_RATE, 2 / 3)


if __name__ == "__main__":
    unittest.main()
