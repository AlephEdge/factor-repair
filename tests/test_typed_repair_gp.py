import random
import unittest

from factor_repair.expressions import Budget, inspect
from gp_repair.market_operator_gp import OperatorFitness
from gp_repair.typed_repair_gp import (
    BinaryGate,
    GateAtom,
    ProtectedTypedRepairGP,
    SoftRepairProgram,
    TypedRepairGPConfig,
    TypedRepairSpace,
    condition_atoms,
)


class TypedRepairGPTests(unittest.TestCase):
    def setUp(self):
        self.space = TypedRepairSpace()
        self.incumbent = self.space.fixed_seeds()[0]
        self.incumbent_atom = self.incumbent.condition

    def test_four_pilot_formulas_are_exact_simple_seeds(self):
        seeds = self.space.fixed_seeds()
        self.assertEqual(len(seeds), 4)
        self.assertEqual(
            seeds[0].compile(),
            "(A) * (1 + 0.5 * (gt(liquidity, 0)))",
        )
        self.assertEqual(
            [seed.condition.canonical_key for seed in seeds],
            [
                ("atom", "liquidity", "higher", 0.0),
                ("atom", "liquidity", "lower", 0.0),
                ("atom", "volatility", "higher", 0.0),
                ("atom", "volatility", "lower", 0.0),
            ],
        )
        self.assertTrue(all(seed.complexity == {
            "nodes": 9, "depth": 5, "atoms": 1} for seed in seeds))

    def test_compiled_ast_matches_the_dsl_node_and_depth_accounting(self):
        programs = [
            self.incumbent,
            SoftRepairProgram(BinaryGate(
                "and", self.incumbent_atom,
                GateAtom("volatility", "lower", 0.5)), 0.75),
            SoftRepairProgram(BinaryGate(
                "or", self.incumbent_atom,
                GateAtom("volatility", "lower", 0.5)), 0.75),
        ]
        names = {"A", "liquidity", "volatility"}
        constants = [-0.5, 0, 0.125, 0.25, 0.375, 0.5, 0.75, 1]
        for program in programs:
            measured = inspect(
                program.compile(), names, Budget(15, 7, 5), constants)
            self.assertEqual(measured["nodes"], program.node_count)
            self.assertEqual(measured["depth"], program.depth)
            self.assertEqual(program.compile().count("A"), 1)
            self.assertLessEqual(program.node_count, 15)
            self.assertLessEqual(program.depth, 7)
            self.assertGreater(program.intensity, 0)

    def test_binary_must_retain_incumbent_and_have_real_boolean_content(self):
        unrelated = SoftRepairProgram(BinaryGate(
            "and", GateAtom("volatility", "higher", 0),
            GateAtom("volatility", "lower", 0.5)), 0.5)
        self.assertFalse(self.space.program_valid(
            unrelated, self.incumbent_atom))

        redundant = SoftRepairProgram(BinaryGate(
            "and", self.incumbent_atom,
            GateAtom("liquidity", "higher", 0.5)), 0.5)
        self.assertFalse(self.space.program_valid(
            redundant, self.incumbent_atom))

        valid = SoftRepairProgram(BinaryGate(
            "and", self.incumbent_atom,
            GateAtom("volatility", "lower", 0.5)), 0.5)
        self.assertTrue(self.space.program_valid(valid, self.incumbent_atom))

    def test_initial_local_seeds_cover_strength_and_directional_selectivity(self):
        higher = self.incumbent
        higher_neighbors = self.space.incumbent_local_seeds(higher)
        self.assertEqual(
            {(item.condition.threshold, item.intensity)
             for item in higher_neighbors},
            {(0.0, 0.375), (0.0, 0.75),
             (-0.5, 0.5), (0.5, 0.5)},
        )
        higher_labels = " ".join(
            step for item in higher_neighbors for step in item.lineage)
        self.assertIn("0.0->0.5:narrower", higher_labels)
        self.assertIn("0.0->-0.5:wider", higher_labels)

        lower = self.space.fixed_seeds()[1]
        lower_labels = " ".join(
            step for item in self.space.incumbent_local_seeds(lower)
            for step in item.lineage)
        self.assertIn("0.0->-0.5:narrower", lower_labels)
        self.assertIn("0.0->0.5:wider", lower_labels)

        gp = ProtectedTypedRepairGP(TypedRepairGPConfig(
            population_size=10, max_unique_evaluations=24), self.space)
        initial = gp._initial_population(higher, random.Random(1))
        self.assertTrue(all(isinstance(item.condition, GateAtom)
                            for item in initial))
        expected = {item.canonical_key for item in higher_neighbors}
        self.assertTrue(expected <= {item.canonical_key for item in initial})

    def test_mutation_and_crossover_preserve_types_budget_and_lineage(self):
        rng = random.Random(18)
        population = list(self.space.fixed_seeds())
        saw_binary = False
        saw_mutation_lineage = False
        saw_crossover_lineage = False
        for _ in range(300):
            parent = rng.choice(population)
            mutant = self.space.mutate(parent, self.incumbent_atom, rng)
            child = self.space.crossover(
                parent, mutant, self.incumbent_atom, rng)
            for program in (mutant, child):
                self.assertTrue(self.space.program_valid(
                    program, self.incumbent_atom))
                self.assertEqual(program.compile().count("A"), 1)
                if isinstance(program.condition, BinaryGate):
                    saw_binary = True
                    self.assertIn(self.incumbent_atom,
                                  condition_atoms(program.condition))
            saw_mutation_lineage |= any(
                item.startswith("mutation:") for item in mutant.lineage)
            saw_crossover_lineage |= any(
                item.startswith("crossover:") for item in child.lineage)
            population.extend((mutant, child))
        self.assertTrue(saw_binary)
        self.assertTrue(saw_mutation_lineage)
        self.assertTrue(saw_crossover_lineage)

    def test_search_creates_binary_offspring_without_enumerating_space(self):
        config = TypedRepairGPConfig(
            population_size=8, generations=5, tournament_size=3,
            elite_size=2, crossover_probability=0.8,
            mutation_probability=1.0, complexity_penalty_per_node=0.0001,
            min_improvement=0.01, max_unique_evaluations=24, seed=2,
        )
        gp = ProtectedTypedRepairGP(config, self.space)

        def evaluator(program):
            if isinstance(program.condition, BinaryGate):
                # Every admissible binary is a useful local extension for this
                # mechanics test; complexity still remains explicitly charged.
                return OperatorFitness(2.0, {"binary": True})
            if program.canonical_key == self.incumbent.canonical_key:
                return 1.0
            return 0.0

        result = gp.search(self.incumbent, evaluator)
        initial = [log.program for log in result.evaluations
                   if log.generation == 0]
        offspring = [log.program for log in result.evaluations
                     if log.generation > 0]
        self.assertTrue(all(isinstance(program.condition, GateAtom)
                            for program in initial))
        self.assertTrue(any(isinstance(program.condition, BinaryGate)
                            for program in offspring))
        self.assertTrue(result.improved)
        self.assertIsInstance(result.selected.condition, BinaryGate)
        self.assertIn(self.incumbent_atom,
                      condition_atoms(result.selected.condition))
        self.assertLess(result.attempted_unique_count,
                        result.reachable_programs)
        self.assertLessEqual(result.attempted_unique_count,
                             config.max_unique_evaluations)
        self.assertTrue(all(log.incumbent_retained
                            for log in result.generations))

    def test_complexity_does_not_make_an_equal_binary_beat_simple_baseline(self):
        gp = ProtectedTypedRepairGP(TypedRepairGPConfig(
            population_size=8, generations=4, mutation_probability=1.0,
            complexity_penalty_per_node=0.001,
            max_unique_evaluations=20, seed=3), self.space)
        result = gp.search(self.incumbent, lambda _program: 1.0)
        self.assertFalse(result.improved)
        self.assertEqual(result.fallback_reason, "no_material_improvement")
        self.assertIs(result.selected, self.incumbent)

    def test_less_negative_candidate_cannot_beat_a_negative_incumbent(self):
        gp = ProtectedTypedRepairGP(TypedRepairGPConfig(
            population_size=8, generations=4, mutation_probability=1.0,
            complexity_penalty_per_node=0.0,
            max_unique_evaluations=20, seed=5), self.space)

        def negative_scores(program):
            if program.canonical_key == self.incumbent.canonical_key:
                return -0.02
            return -0.01

        result = gp.search(self.incumbent, negative_scores)
        self.assertFalse(result.improved)
        self.assertIs(result.selected, self.incumbent)

    def test_no_gate_context_returns_identity_fallback_without_evaluation(self):
        called = False

        def evaluator(_program):
            nonlocal called
            called = True
            return 10.0

        result = ProtectedTypedRepairGP().search(None, evaluator)
        self.assertFalse(called)
        self.assertEqual(result.fallback_reason, "identity_has_no_gate")
        self.assertIsNone(result.selected)


if __name__ == "__main__":
    unittest.main()
