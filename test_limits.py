import math
import unittest

from limits import (NoLimit, check_epsilon_delta, in_power_domain, polynomial_delta,
                    power_function, power_limit, refute_limit)
from polynomial import Polynomial

EPSILONS = (10, 1, 0.1, 1e-3, 1e-6, 1e-9)


class TestPowerLimits(unittest.TestCase):
    def assertDeltaWorks(self, a, alpha, P):
        lim = power_limit(a, alpha, P)
        f = power_function(a, alpha)
        for eps in EPSILONS:
            d = lim.delta(eps)
            self.assertGreater(d, 0)
            ok, x = check_epsilon_delta(f, P, lim.L, eps, d, lim.side,
                                        lambda x: in_power_domain(a, alpha, x))
            self.assertTrue(ok, f"a={a} alpha={alpha} P={P} eps={eps}: fails at x={x}")
        return lim

    def test_values(self):
        self.assertEqual(power_limit(1, 2, 3).L, 4)
        self.assertAlmostEqual(power_limit(2, 1 / 3, 10).L, 2)
        self.assertEqual(power_limit(0, -1, 2).L, 0.5)
        self.assertEqual(power_limit(0, 3, -2).L, -8)
        self.assertEqual(power_limit(5, 0, 5).L, 1)

    def test_delta_works_away_from_a(self):
        for a, alpha, P in [(1, 2, 3), (2, 1 / 3, 10), (0, -1, 2), (0, -1, -2),
                            (0, 3, -2), (0, 0.5, 1e-4), (0, 7, 1.5), (-3, -2.5, 0)]:
            self.assertDeltaWorks(a, alpha, P)

    def test_delta_at_a(self):
        lim = self.assertDeltaWorks(0, 0.5, 0)
        self.assertEqual(lim.side, "right")        # sqrt only defined for x >= 0
        self.assertAlmostEqual(lim.delta(0.1), 0.01)   # delta = eps^(1/alpha) = eps^2
        lim = self.assertDeltaWorks(4, 3, 4)
        self.assertEqual(lim.side, "two-sided")
        self.assertAlmostEqual(lim.delta(8), 2)
        self.assertDeltaWorks(4, 0, 4)

    def test_no_limit(self):
        with self.assertRaises(NoLimit):
            power_limit(0, -1, 0)                  # 1/x blows up
        with self.assertRaises(NoLimit):
            power_limit(0, -2, 0)                  # 1/x^2 -> +inf, still no finite L
        with self.assertRaises(NoLimit):
            power_limit(0, 0.5, -1)                # sqrt undefined left of 0

    def test_delta_is_tight_enough_to_matter(self):
        # a delta much larger than ours fails, so the check has teeth
        f = power_function(0, 2)
        ok, _ = check_epsilon_delta(f, 1, 1, 1e-3, 1.0)
        self.assertFalse(ok)

    def test_wrong_limit_refuted(self):
        f = power_function(1, 2)
        eps, witnesses = refute_limit(f, 3, 5, 4)
        self.assertEqual(eps, 0.5)
        for delta, x in witnesses:
            self.assertTrue(0 < abs(x - 3) < delta)
            self.assertGreaterEqual(abs(f(x) - 5), eps)

    def test_explain_mentions_delta(self):
        text = power_limit(1, 2, 3).explain(0.01)
        self.assertIn("delta", text)
        self.assertIn("mean value theorem", text)


class TestPolynomialLimits(unittest.TestCase):
    def test_polynomial_delta(self):
        x = Polynomial.x()
        for p in (x**3 - 3 * x + 2, -2 * x**4 + x, Polynomial([7]), 5 * x - 1):
            for P in (-2.5, 0, 1, 3.3):
                for eps in EPSILONS:
                    d = polynomial_delta(p, P, eps)
                    ok, xx = check_epsilon_delta(p, P, p(P), eps, d)
                    self.assertTrue(ok, f"{p} at {P}, eps={eps}: fails at {xx}")

    def test_matches_power_for_integer_alpha(self):
        x = Polynomial.x()
        p = (x - 1) ** 3
        self.assertEqual(p(4), power_limit(1, 3, 4).L)


if __name__ == "__main__":
    unittest.main()
