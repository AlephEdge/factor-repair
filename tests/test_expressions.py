import unittest

import numpy as np

from factor_repair.expressions import Budget, ExpressionError, canonical, evaluate, expand, inspect


class ExpressionTests(unittest.TestCase):
    def test_arbitrary_python_is_rejected(self):
        for text in ["__import__('os').system('id')", "A[0]", "A.mean()", "[x for x in A]", "A ** 2", "True", "A > 0"]:
            with self.subTest(text=text), self.assertRaises(ExpressionError):
                inspect(text, {"A"}, Budget(), [0, 1, 2])

    def test_protected_math_and_gate(self):
        env = {"A": np.array([0., -2., 2.]), "B": np.array([0., 0., -2.])}
        np.testing.assert_allclose(evaluate("A / B", env), [0, -2e6, -1])
        np.testing.assert_allclose(evaluate("log(A) * gt(A, 0)", env), [0, 0, np.log(3)])

    def test_alias_cannot_reset_budget(self):
        expression = expand("C * C", {"C": "A + B"})
        cost = inspect(expression, {"A", "B"}, Budget(), [0, 1])
        self.assertEqual(cost["nodes"], 7)
        with self.assertRaises(ExpressionError):
            inspect(expression, {"A", "B"}, Budget(nodes=3), [0, 1])
        with self.assertRaises(ExpressionError):
            expand("C", {"C": "D", "D": "C"})

    def test_equivalence_respects_protected_division(self):
        self.assertEqual(canonical("A*(B+1)"), canonical("A*B+A"))
        self.assertEqual(canonical("A+B"), canonical("B+A"))
        self.assertNotEqual(canonical("A/A"), canonical("1"))

    def test_unbounded_parameters_rejected(self):
        with self.assertRaises(ExpressionError):
            inspect("A * 0.123456", {"A"}, Budget(), [0, 1])


if __name__ == "__main__":
    unittest.main()
