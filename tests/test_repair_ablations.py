import unittest
import pandas as pd
from gp_repair.market_operator_gp import OperatorFitness
from gp_repair.typed_repair_gp import GateAtom
from scripts.run_repair_ablations import BudgetMatchedRandomSearch
from scripts.report_repair_ablations import paired_quarter_summary
from scripts.run_second_stage_comparison import formula, RULES
from gp_repair.residual_typed_gp import ResidualTypedSpace, ResidualRepairProgram
from gp_repair.residual_typed_gp import ProtectedResidualTypedGP, ResidualTypedGPConfig
from scripts.run_static_calibration import choose_once


class RepairAblationTests(unittest.TestCase):
    def test_no_node_tax_keeps_hard_caps_and_deployment_thresholds(self):
        from dataclasses import asdict, replace
        base = ResidualTypedGPConfig()
        changed = replace(base, complexity_penalty_per_extra_node=0)
        differences = [k for k,v in asdict(base).items() if asdict(changed)[k] != v]
        self.assertEqual(differences, ['complexity_penalty_per_extra_node'])
        incumbent = GateAtom('liquidity','higher',0)
        program = ResidualRepairProgram('and',.125,GateAtom('volatility','lower',0))
        self.assertTrue(ResidualTypedSpace().program_valid(program,incumbent))
        raw = OperatorFitness(.0011,{'recent_mean_paired_delta':.0011,'win_rate':1.0})
        self.assertLess(ProtectedResidualTypedGP(base)._score(program,incumbent,raw).adjusted_objective,0)
        self.assertAlmostEqual(ProtectedResidualTypedGP(changed)._score(program,incumbent,raw).adjusted_objective,.0011)

    def test_static_calibration_cannot_use_future_or_unsettled_returns(self):
        rows = []
        for policy, early in [('market_state',0),('static_HL',.02),
                              ('static_HH',.01),('static_LH',0),('static_LL',0)]:
            for date, value in [('2022-12-28',early),
                                ('2022-12-30',100 if policy=='static_HH' else 0),
                                ('2023-01-03',100 if policy=='static_LL' else 0)]:
                rows.append(dict(policy=policy,date=date,net_return=value))
        choice,_ = choose_once(pd.DataFrame(rows),pd.to_datetime(['2022-12-28','2023-01-03']))
        self.assertEqual(choice,'static_HL')

    def test_fixed_second_stage_adds_only_the_complementary_feature(self):
        from scripts.analysis.evaluate_residual_typed_gp import protected_atom
        candidates = ['liquidity_high_soft', 'liquidity_low_soft',
                      'volatility_high_soft', 'volatility_low_soft']
        for candidate in candidates:
            incumbent = protected_atom(candidate)
            for rule, (liq, vol, strength) in RULES.items():
                other = 'volatility' if incumbent.feature == 'liquidity' else 'liquidity'
                program = ResidualRepairProgram('and', strength,
                    GateAtom(other, vol if other == 'volatility' else liq, 0))
                self.assertTrue(ResidualTypedSpace().program_valid(program, incumbent))
                expression = formula('A', candidate, rule)
                self.assertEqual(expression, program.compile(incumbent))
                self.assertEqual(expression.count('A'), 1)
                self.assertEqual(formula('A', 'original', rule), 'A')

    def test_high_confirmation_preserves_base_outside_both_conditions(self):
        import numpy as np
        from factor_repair.expressions import evaluate
        from scripts.run_second_stage_comparison import HIGH_CONFIRMATION_RULES
        from scripts.analysis.evaluate_residual_typed_gp import protected_atom
        for candidate in ['liquidity_high_soft', 'liquidity_low_soft',
                          'volatility_high_soft', 'volatility_low_soft']:
            incumbent = protected_atom(candidate)
            other = 'volatility' if incumbent.feature == 'liquidity' else 'liquidity'
            sign = 1 if incumbent.direction == 'higher' else -1
            env = {'A': np.array([-0.8, -0.2, 0.4, 0.9]),
                   incumbent.feature: np.array([-1, 1, 1, -1])*sign,
                   other: np.array([1, -1, 1, -1])}
            for policy, (_, _, strength) in HIGH_CONFIRMATION_RULES.items():
                actual = evaluate(formula('A', candidate, policy, HIGH_CONFIRMATION_RULES), env)
                np.testing.assert_allclose(actual, env['A']*np.array([1, 1.5, 1.5*(1+strength), 1]))
                self.assertEqual(formula('A', 'original', policy, HIGH_CONFIRMATION_RULES), 'A')

    def test_quarter_comparison_excludes_incomplete_quarter(self):
        rows = []
        for quarter, left, right, partial in [
            ('2025Q4', .02, .01, False),
            ('2026Q1', .03, .02, False),
            ('2026Q2', 100, -100, True),
        ]:
            for policy, value in [('left', left), ('right', right)]:
                rows.append(dict(market='test', quarter=quarter, policy=policy,
                                 return_=value, partial_quarter=partial))
        wins, interval = paired_quarter_summary(pd.DataFrame(rows), 'test', 'left', 'right')
        self.assertEqual(wins, '2/2')
        self.assertEqual(interval, '+1.000 [+1.000, +1.000]')

    def test_fixed_budget_legality_and_no_adaptive_proposals(self):
        for feature in ('liquidity', 'volatility'):
            for direction in ('higher', 'lower'):
                incumbent = GateAtom(feature, direction, 0)
                seen = []
                search = BudgetMatchedRandomSearch()
                def score(program):
                    seen.append(program.canonical_key)
                    return OperatorFitness(0.01 if program.mode != 'identity' else 0,
                        {'recent_mean_paired_delta': 0.01 if program.mode != 'identity' else 0, 'win_rate': 1.0})
                result = search.search(incumbent, score)
                self.assertEqual(len(seen), 12)
                self.assertEqual(len(set(seen)), 12)
                self.assertEqual(result.attempted_unique_count, 12)
                self.assertEqual(len(result.generations), 1)
                self.assertTrue(all(search.space.program_valid(p, incumbent) for p in search.drawn))
                self.assertEqual(search.drawn[:4], list(search.space.fixed_seeds()))
                other = BudgetMatchedRandomSearch()
                other.search(incumbent, lambda p: OperatorFitness(-1, {'win_rate': 0}))
                self.assertEqual([p.canonical_key for p in search.drawn], [p.canonical_key for p in other.drawn])

    def test_same_deployment_gate_keeps_identity_when_gain_is_too_small(self):
        search = BudgetMatchedRandomSearch()
        result = search.search(GateAtom('liquidity', 'higher', 0), lambda p: OperatorFitness(
            .0009, {'recent_mean_paired_delta': .0009, 'win_rate': 1.0}))
        self.assertFalse(result.improved)
        self.assertEqual(result.selected.mode, 'identity')
        self.assertEqual(result.fallback_reason, 'no_robust_residual_gain')

if __name__ == '__main__':
    unittest.main()
