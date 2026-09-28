import math
import random
import unittest

from gp_repair.market_operator_gp import (
    LOCAL_INTENSITIES,
    LocalIntensityGenome,
    LocalIntensityGPConfig,
    LocalIntensitySpace,
    MarketOperatorGPConfig,
    MarketOperatorSpace,
    OperatorFitness,
    ProtectedLocalIntensityGP,
    ProtectedMarketOperatorGP,
    SoftConditionGenome,
    deduplicate,
)


class MarketOperatorGPTests(unittest.TestCase):
    def setUp(self):
        self.space = MarketOperatorSpace(
            thresholds={
                "liquidity": (-0.5, 0.0, 0.5),
                "volatility": (-0.5, 0.0, 0.5),
            },
            intensities=(0.25, 0.5, 1.0),
        )

    def test_four_current_formulas_are_exact_protected_seeds(self):
        seeds = self.space.fixed_seeds()
        self.assertEqual(
            [item.operation_id for item in seeds],
            [
                "liquidity_high_soft", "liquidity_low_soft",
                "volatility_high_soft", "volatility_low_soft",
            ],
        )
        self.assertEqual(
            seeds[0].expression("A"),
            "(A) * (1 + 0.5 * gt(liquidity, 0))",
        )
        self.assertEqual(
            seeds[-1].expression("BASE"),
            "(BASE) * (1 + 0.5 * lt(volatility, 0))",
        )
        self.assertTrue(all(item.source == "protected_seed" for item in seeds))

    def test_identity_supports_the_original_as_a_protected_incumbent(self):
        original = SoftConditionGenome.identity()
        self.assertTrue(original.is_identity)
        self.assertEqual(original.operation_id, "original")
        self.assertEqual(original.expression("alpha"), "alpha")
        self.assertTrue(self.space.contains(original))
        with self.assertRaises(ValueError):
            SoftConditionGenome(None, intensity=0.5)

    def test_semantic_deduplication_ignores_provenance(self):
        left = SoftConditionGenome(
            "liquidity", "higher", 0, 0.5, source="protected_seed")
        right = SoftConditionGenome(
            "liquidity", "higher", 0, 0.5, source="gp_mutation")
        unique = deduplicate([left, right, SoftConditionGenome.identity()])
        self.assertEqual(len(unique), 2)
        self.assertIs(unique[0], left)

    def test_mutation_and_crossover_stay_inside_the_one_gate_grammar(self):
        rng = random.Random(29)
        population = list(self.space.fixed_seeds())
        for _ in range(100):
            parent = rng.choice(population)
            mutant = self.space.mutate(parent, rng)
            child = self.space.crossover(parent, mutant, rng)
            self.assertTrue(self.space.contains(mutant))
            self.assertTrue(self.space.contains(child))
            self.assertEqual(mutant.expression("BASE").count("BASE"), 1)
            self.assertEqual(child.expression("BASE").count("BASE"), 1)
            self.assertEqual(mutant.expression("BASE").count("gt(")
                             + mutant.expression("BASE").count("lt("), 1)
            population.extend((mutant, child))

    def test_incumbent_is_retained_and_no_gain_falls_back_unchanged(self):
        incumbent = self.space.fixed_seeds()[0]
        gp = ProtectedMarketOperatorGP(
            MarketOperatorGPConfig(
                population_size=9, generations=4, tournament_size=3,
                elite_size=2, min_improvement=0.01, seed=3,
            ),
            self.space,
        )
        result = gp.search(
            incumbent,
            lambda genome: OperatorFitness(
                1.0 if genome.semantic_key == incumbent.semantic_key else 0.5,
                {"source_check": genome.source},
            ),
        )
        self.assertFalse(result.improved)
        self.assertEqual(result.fallback_reason, "no_material_improvement")
        self.assertEqual(result.selected.semantic_key, incumbent.semantic_key)
        self.assertTrue(all(item.incumbent_retained for item in result.generations))
        self.assertTrue(all(
            item.population_size == item.unique_count
            for item in result.generations
        ))

    def test_gp_selects_a_materially_better_simple_operator(self):
        incumbent = SoftConditionGenome(
            "liquidity", "higher", 0, 0.5, source="incumbent")
        target = SoftConditionGenome("volatility", "lower", 0.5, 1.0)
        gp = ProtectedMarketOperatorGP(
            MarketOperatorGPConfig(
                population_size=20, generations=3, tournament_size=3,
                elite_size=2, min_improvement=0.1, seed=11,
            ),
            self.space,
        )

        def evaluator(genome):
            if genome.semantic_key == target.semantic_key:
                return OperatorFitness(2.0, {"gain": 1.0})
            if genome.semantic_key == incumbent.semantic_key:
                return 1.0
            return 0.0

        result = gp.search(incumbent, evaluator)
        self.assertTrue(result.improved)
        self.assertIsNone(result.fallback_reason)
        self.assertEqual(result.selected.semantic_key, target.semantic_key)
        self.assertEqual(result.selected_score, 2.0)
        self.assertEqual(result.as_dict()["selected"]["expression"],
                         target.expression())

    def test_candidate_and_incumbent_evaluation_failures_are_safe(self):
        incumbent = SoftConditionGenome.identity()
        gp = ProtectedMarketOperatorGP(
            MarketOperatorGPConfig(
                population_size=8, generations=2, tournament_size=2,
                elite_size=1, seed=5,
            ),
            self.space,
        )

        def candidate_failures(genome):
            if genome.is_identity:
                return 0.0
            if genome.feature == "liquidity":
                raise RuntimeError("bad fold")
            return math.nan

        result = gp.search(incumbent, candidate_failures)
        self.assertEqual(result.selected.semantic_key, incumbent.semantic_key)
        self.assertIn(result.fallback_reason,
                      {"no_valid_challenger", "no_material_improvement"})
        self.assertTrue(any(item.status == "failed"
                            for item in result.evaluations))

        broken = gp.search(incumbent, lambda _genome: math.nan)
        self.assertEqual(broken.selected.semantic_key, incumbent.semantic_key)
        self.assertEqual(broken.fallback_reason, "incumbent_evaluation_failed")
        self.assertIsNone(broken.incumbent_score)

    def test_relative_intensity_keeps_each_contexts_own_gate(self):
        relative = LocalIntensityGenome(0.75)
        china_context = SoftConditionGenome(
            "liquidity", "higher", 0, 0.5, source="historical_incumbent")
        us_context = SoftConditionGenome(
            "volatility", "lower", 0.5, 0.5,
            source="historical_incumbent")

        china = relative.apply_to(china_context)
        us = relative.apply_to(us_context)
        self.assertEqual(
            (china.feature, china.direction, china.threshold, china.intensity),
            ("liquidity", "higher", 0, 0.75),
        )
        self.assertEqual(
            (us.feature, us.direction, us.threshold, us.intensity),
            ("volatility", "lower", 0.5, 0.75),
        )
        self.assertIn("gt(liquidity, 0)", relative.expression(china_context))
        self.assertIn("lt(volatility, 0.5)", relative.expression(us_context))

    def test_local_intensity_space_is_the_fixed_six_point_grid(self):
        space = LocalIntensitySpace()
        self.assertEqual(space.intensities, LOCAL_INTENSITIES)
        incumbent = LocalIntensityGenome(0.5)
        rng = random.Random(4)
        mutations = {space.mutate(incumbent, rng).intensity for _ in range(30)}
        self.assertEqual(mutations, {0.375, 0.75})
        child = space.crossover(
            LocalIntensityGenome(0.25), LocalIntensityGenome(0.75), rng)
        self.assertEqual(child.intensity, 0.5)

    def test_local_intensity_gp_improves_only_c_and_keeps_incumbent_safe(self):
        current = SoftConditionGenome(
            "volatility", "lower", 0.5, 0.5,
            source="market_state_incumbent")
        gp = ProtectedLocalIntensityGP(
            LocalIntensityGPConfig(
                population_size=6, generations=2, tournament_size=2,
                elite_size=1, min_improvement=0.1, seed=6))

        result = gp.search(
            current,
            lambda gene: OperatorFitness(
                2.0 if gene.intensity == 0.75 else (
                    1.0 if gene.intensity == 0.5 else 0.0),
                {"contextual_payoff": gene.intensity},
            ),
        )
        self.assertTrue(result.improved)
        self.assertEqual(result.selected_gene.intensity, 0.75)
        self.assertEqual(result.selected_operator.feature, current.feature)
        self.assertEqual(result.selected_operator.direction, current.direction)
        self.assertEqual(result.selected_operator.threshold, current.threshold)
        self.assertEqual(result.selected_operator.intensity, 0.75)
        self.assertTrue(all(item.incumbent_retained
                            for item in result.generations))

        fallback = gp.search(
            current,
            lambda gene: 1.0 if gene.intensity == 0.5 else 0.5,
        )
        self.assertFalse(fallback.improved)
        self.assertEqual(fallback.fallback_reason, "no_material_improvement")
        self.assertIs(fallback.selected_operator, current)

    def test_local_intensity_gp_leaves_identity_untouched(self):
        called = False

        def evaluator(_gene):
            nonlocal called
            called = True
            return 1.0

        original = SoftConditionGenome.identity()
        result = ProtectedLocalIntensityGP().search(original, evaluator)
        self.assertFalse(called)
        self.assertFalse(result.improved)
        self.assertEqual(result.fallback_reason, "identity_has_no_gate")
        self.assertIs(result.selected_operator, original)
        self.assertIsNone(result.selected_gene)


if __name__ == "__main__":
    unittest.main()
