import itertools
import math
import random
import unittest
from fractions import Fraction

from polynomial import Polynomial
from valuation import RationalFunction as RF, check_valuation_axioms

X = RF.x()


def random_rf(rng: random.Random) -> RF:
    def poly():
        n = rng.randint(0, 4)
        return Polynomial([rng.randint(-5, 5) for _ in range(n)] + [rng.choice([-3, -1, 1, 2])])
    return RF(poly(), poly())


class TestField(unittest.TestCase):
    def test_lowest_terms(self):
        f = RF(Polynomial([-1, 0, 1]), Polynomial([-2, 2]))   # (x^2-1)/(2x-2) = (x+1)/2
        self.assertEqual(f, RF(Polynomial([Fraction(1, 2), Fraction(1, 2)])))
        self.assertEqual(f.den, Polynomial([1]))

    def test_field_axioms(self):
        rng = random.Random(0)
        fs = [random_rf(rng) for _ in range(6)]
        for f, g, h in itertools.combinations(fs, 3):
            self.assertEqual(f + g, g + f)
            self.assertEqual(f * (g + h), f * g + f * h)
            self.assertEqual((f * g) * h, f * (g * h))
        for f in fs:
            self.assertEqual(f * f.inverse(), 1)
            self.assertEqual(f - f, 0)

    def test_zero_has_no_inverse(self):
        with self.assertRaises(ZeroDivisionError):
            RF(0).inverse()


class TestDegreeValuation(unittest.TestCase):
    def test_polynomial_degree(self):
        p = Polynomial([1, 0, 3])
        self.assertEqual(RF(p).degree(), p.degree)
        self.assertEqual(RF(p).valuation(), -2)

    def test_rational_degree(self):
        f = (X**3 + 2 * X) / (X - 1)
        self.assertEqual(f.degree(), 2)
        self.assertEqual((1 / X).valuation(), 1)          # uniformizer
        self.assertEqual(RF(0).degree(), -math.inf)
        self.assertEqual(RF(0).valuation(), math.inf)
        self.assertEqual(RF(7).valuation(), 0)            # constants are units

    def test_axioms_random(self):
        rng = random.Random(1)
        fs = [random_rf(rng) for _ in range(12)] + [RF(0), RF(5)]
        for f, g in itertools.product(fs, repeat=2):
            for name, ok in check_valuation_axioms(f, g).items():
                self.assertTrue(ok, f"{name} fails for f={f}, g={g}")

    def test_degree_is_not_itself_a_valuation(self):
        # v = deg would need deg(f+g) >= min(deg f, deg g); it fails:
        f, g = X**2 + 1, -X**2
        self.assertLess((f + g).degree(), min(f.degree(), g.degree()))

    def test_abs_value(self):
        self.assertEqual((X**3).abs_value(2), 8)
        self.assertEqual((1 / X).abs_value(2), 0.5)
        self.assertEqual(RF(0).abs_value(), 0)


class TestRingAndResidue(unittest.TestCase):
    def test_valuation_ring(self):
        self.assertTrue(RF(3).in_valuation_ring())
        self.assertTrue((1 / X).in_maximal_ideal())
        self.assertFalse(X.in_valuation_ring())

    def test_residue_is_limit_at_infinity(self):
        h = (2 * X**2 + 1) / (X**2 - X)
        self.assertEqual(h.residue(), 2)
        self.assertAlmostEqual(float(h(1e8)), 2, places=6)
        self.assertEqual((1 / X).residue(), 0)
        with self.assertRaises(ValueError):
            X.residue()

    def test_residue_is_ring_homomorphism(self):
        a = (2 * X + 1) / (X - 3)
        b = (X**2 - 1) / (5 * X**2 + X)
        self.assertEqual((a + b).residue(), a.residue() + b.residue())
        self.assertEqual((a * b).residue(), a.residue() * b.residue())

    def test_laurent_at_infinity(self):
        # 1/(x - 1) = x^-1 + x^-2 + x^-3 + ...
        terms = (1 / (X - 1)).laurent_at_infinity(4)
        self.assertEqual(terms, [(-1, 1), (-2, 1), (-3, 1), (-4, 1)])
        h = (X**3 + 2 * X) / (X - 1)                     # = x^2 + x + 3 + 3/x + 3/x^2 + ...
        self.assertEqual(h.laurent_at_infinity(5),
                         [(2, 1), (1, 1), (0, 3), (-1, 3), (-2, 3)])
        self.assertEqual(h.laurent_at_infinity(1)[0][0], h.degree())

    def test_ord_at_finite_places(self):
        h = (X**2 * (X - 2)) / ((X - 1) ** 3)
        self.assertEqual(h.ord_at(0), 2)
        self.assertEqual(h.ord_at(2), 1)
        self.assertEqual(h.ord_at(1), -3)
        self.assertEqual(h.ord_at(7), 0)
        # product formula analogue: sum of ord over all places (with multiplicity) = 0
        self.assertEqual(h.ord_at(0) + h.ord_at(1) + h.ord_at(2) + h.valuation(), 0)


if __name__ == "__main__":
    unittest.main()
