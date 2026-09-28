import random
import unittest

from factor_repair.expressions import Budget, inspect
from gp_repair.market_operator_gp import OperatorFitness
from gp_repair.residual_typed_gp import (
    ProtectedResidualTypedGP,
    ResidualRepairProgram,
    ResidualTypedGPConfig,
    ResidualTypedSpace,
)
from gp_repair.typed_repair_gp import GateAtom


class ResidualTypedGPTests(unittest.TestCase):
    def setUp(self):
        self.space = ResidualTypedSpace()
        self.incumbent = GateAtom("volatility", "lower", 0)

    def test_identity_is_exact_protected_formula(self):
        identity = self.space.identity()
        self.assertEqual(
            identity.compile(self.incumbent),
            "(A) * (1 + 0.5 * (lt(volatility, 0)))",
        )
        self.assertEqual(identity.complexity, {
            "nodes": 9, "depth": 5, "residual_atoms": 0,
            "extra_nodes_vs_protected": 0,
        })

    def test_every_nonzero_program_keeps_protected_base(self):
        programs = [
            ResidualRepairProgram("incumbent", 0.125),
            ResidualRepairProgram(
                "and", 0.25, GateAtom("liquidity", "higher", 0.5)),
        ]
        for program in programs:
            expression = program.compile(self.incumbent)
            self.assertIn(
                "(A) * (1 + 0.5 * (lt(volatility, 0)))", expression)
            self.assertEqual(expression.count("A"), 1)
            measured = inspect(
                expression, {"A", "liquidity", "volatility"},
                Budget(21, 6, 8),
                [-0.5, 0, 0.0625, 0.125, 0.25, 0.5, 1],
            )
            self.assertEqual(measured["nodes"], program.node_count)
            self.assertEqual(measured["depth"], program.depth)

    def test_negative_companion_counts_unary_minus_node_and_depth(self):
        positive = ResidualRepairProgram(
            "and", 0.125, GateAtom("liquidity", "higher", 0.5))
        negative = ResidualRepairProgram(
            "and", 0.125, GateAtom("liquidity", "higher", -0.5))
        self.assertEqual((positive.node_count, positive.depth), (21, 6))
        self.assertEqual((negative.node_count, negative.depth), (22, 7))
        names = {"A", "liquidity", "volatility"}
        constants = [-0.5, 0, 0.125, 0.5, 1]
        for program in (positive, negative):
            measured = inspect(
                program.compile(self.incumbent), names,
                Budget(22, 7, 8), constants)
            self.assertEqual(measured["nodes"], program.node_count)
            self.assertEqual(measured["depth"], program.depth)
            self.assertTrue(self.space.program_valid(
                program, self.incumbent))

    def test_negative_companion_pays_its_extra_complexity_node(self):
        gp = ProtectedResidualTypedGP(ResidualTypedGPConfig(
            complexity_penalty_per_extra_node=0.0001), self.space)
        positive = ResidualRepairProgram(
            "and", 0.125, GateAtom("liquidity", "higher", 0.5))
        negative = ResidualRepairProgram(
            "and", 0.125, GateAtom("liquidity", "higher", -0.5))
        raw = OperatorFitness(0.01, {
            "recent_mean_paired_delta": 0.01, "win_rate": 1.0})
        positive_score = gp._score(positive, self.incumbent, raw)
        negative_score = gp._score(negative, self.incumbent, raw)
        self.assertAlmostEqual(positive_score.complexity_charge, 0.0012)
        self.assertAlmostEqual(negative_score.complexity_charge, 0.0013)
        self.assertAlmostEqual(
            positive_score.adjusted_objective
            - negative_score.adjusted_objective,
            0.0001,
        )

    def test_grammar_rejects_redundant_or_free_conditions(self):
        broader_same_direction = ResidualRepairProgram(
            "and", 0.125, GateAtom("volatility", "lower", 0.5))
        stricter_same_direction = ResidualRepairProgram(
            "and", 0.125, GateAtom("volatility", "lower", -0.5))
        cross_feature = ResidualRepairProgram(
            "and", 0.125, GateAtom("liquidity", "higher", 0.5))
        self.assertFalse(self.space.program_valid(
            broader_same_direction, self.incumbent))
        self.assertTrue(self.space.program_valid(
            stricter_same_direction, self.incumbent))
        self.assertTrue(self.space.program_valid(
            cross_feature, self.incumbent))
        with self.assertRaises(ValueError):
            ResidualRepairProgram("incumbent", 0.125,
                                  GateAtom("liquidity", "higher", 0))
        with self.assertRaises(ValueError):
            ResidualRepairProgram("identity", 0.0625)

    def test_relative_program_rebinds_without_changing_identity(self):
        program = ResidualRepairProgram(
            "and", 0.125, GateAtom("liquidity", "higher", 0))
        other = GateAtom("volatility", "higher", 0)
        self.assertEqual(program.canonical_key, program.canonical_key)
        self.assertNotEqual(
            program.compile(self.incumbent), program.compile(other))
        self.assertIn("lt(volatility, 0)", program.compile(self.incumbent))
        self.assertIn("gt(volatility, 0)", program.compile(other))

    def test_mutation_creates_and_tree_and_crossover_preserves_grammar(self):
        rng = random.Random(9)
        parent = ResidualRepairProgram("incumbent", 0.125)
        children = [self.space.mutate(parent, self.incumbent, rng)
                    for _ in range(80)]
        trees = [item for item in children if item.mode == "and"]
        self.assertTrue(trees)
        child = self.space.crossover(
            trees[0], ResidualRepairProgram("incumbent", 0.25),
            self.incumbent, rng)
        self.assertTrue(self.space.program_valid(child, self.incumbent))

    def test_search_requires_all_three_frozen_deployment_gates(self):
        config = ResidualTypedGPConfig(
            population_size=6, generations=5, max_unique_evaluations=12,
            complexity_penalty_per_extra_node=0.0, seed=4)
        search = ProtectedResidualTypedGP(config, self.space)

        def accepted(program):
            if program.mode == "identity":
                return OperatorFitness(0.0, {
                    "recent_mean_paired_delta": 0.0, "win_rate": 0.0})
            mean = 0.002 if program.mode == "and" else 0.0009
            return OperatorFitness(mean - 0.0001, {
                "recent_mean_paired_delta": mean,
                "win_rate": 2 / 3,
            })

        result = search.search(self.incumbent, accepted)
        self.assertTrue(result.improved)
        self.assertEqual(result.selected.mode, "and")
        self.assertLess(result.attempted_unique_count,
                        result.reachable_programs)
        self.assertLessEqual(result.attempted_unique_count,
                             config.max_unique_evaluations)
        self.assertTrue(all(item.identity_retained
                            for item in result.generations))
        self.assertTrue(any(
            item.generation > 0 and item.program.mode == "and"
            for item in result.evaluations))

        for mean, lower_bound, win_rate in (
            (0.00099, 0.0005, 1.0),
            (0.002, -0.0001, 1.0),
            (0.002, 0.001, 1 / 3),
        ):
            def rejected(program, mean=mean, lower_bound=lower_bound,
                         win_rate=win_rate):
                if program.mode == "identity":
                    return OperatorFitness(0.0, {
                        "recent_mean_paired_delta": 0.0,
                        "win_rate": 0.0,
                    })
                return OperatorFitness(lower_bound, {
                    "recent_mean_paired_delta": mean,
                    "win_rate": win_rate,
                })

            failed = search.search(self.incumbent, rejected)
            self.assertFalse(failed.improved)
            self.assertEqual(failed.selected.mode, "identity")


if __name__ == "__main__":
    unittest.main()
