import unittest

import numpy as np
import pandas as pd

from gp_repair.typed_repair_gp import GateAtom, SoftRepairProgram
from scripts.analysis.evaluate_typed_repair_gp import (
    country_equal_weight_return,
    make_quarter_view,
    program_key,
    protected_program,
    recent_fitness_evaluator,
)


class _FakeCache:
    def __init__(self):
        self.calls = []

    def paired_delta(self, program, historical_quarter, requested_for):
        self.calls.append((program_key(program), historical_quarter, requested_for))
        return {"paired_delta": {
            "2023Q2": 0.01, "2023Q3": 0.02, "2023Q4": 0.03,
        }[historical_quarter]}


class TypedRepairRunnerTests(unittest.TestCase):
    def test_recent_fitness_uses_only_three_strictly_prior_quarters(self):
        cache = _FakeCache()
        evaluator, history = recent_fitness_evaluator(
            cache, "2024Q1", ["2023Q1", "2023Q2", "2023Q3", "2023Q4"],
            recent_quarters=3, se_penalty=0.25,
            protected_incumbent=SoftRepairProgram(
                GateAtom("volatility", "lower", 0), 0.5))
        program = SoftRepairProgram(GateAtom("liquidity", "higher", 0), 0.5)
        score = evaluator(program)
        self.assertEqual(history, ["2023Q2", "2023Q3", "2023Q4"])
        self.assertEqual(
            [item[1] for item in cache.calls],
            ["2023Q2", "2023Q3", "2023Q4"])
        self.assertTrue(all(item[2] == "2024Q1" for item in cache.calls))
        expected_se = np.std([.01, .02, .03], ddof=1) / np.sqrt(3)
        self.assertAlmostEqual(score.objective, .02 - .25 * expected_se)
        self.assertLess(
            score.metrics["max_training_quarter_index"],
            score.metrics["decision_quarter_index"])

    def test_protected_incumbent_is_zero_control_without_replay(self):
        cache = _FakeCache()
        incumbent = SoftRepairProgram(
            GateAtom("liquidity", "higher", 0), 0.5)
        evaluator, _ = recent_fitness_evaluator(
            cache, "2024Q1", ["2023Q2", "2023Q3", "2023Q4"],
            recent_quarters=3, se_penalty=0.25,
            protected_incumbent=incumbent)
        score = evaluator(incumbent)
        self.assertEqual(score.objective, 0.0)
        self.assertTrue(score.metrics["protected_control"])
        self.assertEqual(cache.calls, [])

    def test_country_fitness_daily_equal_weights_before_compounding(self):
        index = pd.to_datetime(["2024-01-02", "2024-01-03"])
        left = pd.Series([0.10, -0.10], index=index)
        right = pd.Series([0.0, 0.0], index=index)
        result = country_equal_weight_return([left, right])
        daily_then_compound = (1.05 * 0.95) - 1
        mean_of_market_compounds = (((1.1 * 0.9) - 1) + 0.0) / 2
        self.assertAlmostEqual(result, daily_then_compound)
        self.assertNotAlmostEqual(result, mean_of_market_compounds)

    def test_settled_training_rows_stop_before_unresolved_quarter_end(self):
        dates = pd.bdate_range("2024-03-14", periods=12)
        rows = []
        label_ends = list(dates[1:]) + [pd.Timestamp("2024-04-01")]
        for date, label_end in zip(dates, label_ends):
            for asset in ("A", "B"):
                rows.append({"date": date, "asset": asset,
                             "label_end": label_end})
        frame = pd.DataFrame(rows)
        view = make_quarter_view(frame, "2024Q1")
        self.assertEqual(view.full_frame.date.nunique(), 12)
        self.assertEqual(view.settled_frame.date.nunique(), 11)
        self.assertLessEqual(view.max_settled_label_end, view.quarter_end)

    def test_protected_program_is_the_exact_pilot_gate(self):
        program = protected_program("volatility_low_soft")
        self.assertEqual(program.condition.canonical_key,
                         ("atom", "volatility", "lower", 0.0))
        self.assertEqual(program.intensity, 0.5)
        self.assertIsNone(protected_program("original"))


if __name__ == "__main__":
    unittest.main()
