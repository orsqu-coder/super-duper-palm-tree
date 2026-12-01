import itertools
import math
import random
import unittest
from fractions import Fraction

from polynomial import Polynomial
from polyring import (Integers, IntegersMod, MatrixRing, Poly, PolynomialRing, Rationals)

Z, Q = Integers(), Rationals()


def rand_poly(PR, rng, max_deg=3):
    R = PR.base
    els = R.elements()

    def coef():
        if els is not None:
            return rng.choice(els)
        if isinstance(R, MatrixRing):
            return tuple(tuple(rng.randint(-3, 3) for _ in range(R.k)) for _ in range(R.k))
        if isinstance(R, PolynomialRing):
            return rand_poly(R, rng, 2)
        return rng.randint(-5, 5)

    return PR([coef() for _ in range(rng.randint(0, max_deg + 1))])


RINGS = [PolynomialRing(Z), PolynomialRing(Q), PolynomialRing(IntegersMod(6)),
         PolynomialRing(IntegersMod(4)), PolynomialRing(IntegersMod(7)),
         PolynomialRing(MatrixRing(Z, 2)), PolynomialRing(PolynomialRing(Z), "Y")]


class TestRingAxioms(unittest.TestCase):
    def test_axioms(self):
        rng = random.Random(0)
        for PR in RINGS:
            ps = [rand_poly(PR, rng) for _ in range(5)] + [PR.zero, PR.one]
            for f, g, h in itertools.product(ps, repeat=3):
                self.assertEqual((f + g) + h, f + (g + h), PR)
                self.assertEqual((f * g) * h, f * (g * h), PR)
                self.assertEqual(f * (g + h), f * g + f * h, PR)
                self.assertEqual((f + g) * h, f * h + g * h, PR)
            for f, g in itertools.product(ps, repeat=2):
                self.assertEqual(f + g, g + f, PR)
                if PR.is_commutative:
                    self.assertEqual(f * g, g * f, PR)
            for f in ps:
                self.assertEqual(f + PR.zero, f)
                self.assertEqual(f * PR.one, f)
                self.assertEqual(PR.one * f, f)
                self.assertTrue((f - f).is_zero())

    def test_formal_equality_is_coefficientwise(self):
        ZX = PolynomialRing(Z)
        self.assertEqual(ZX([1, 2, 0, 0]), ZX([1, 2]))
        self.assertNotEqual(ZX([1, 2]), ZX([1, 2, 3]))
        self.assertEqual(ZX([]).degree, -math.inf)

    def test_multiplication_rule(self):
        # (a X^i)(b X^j) = (a b) X^(i+j)
        ZX = PolynomialRing(Z)
        self.assertEqual(ZX.monomial(3, 2) * ZX.monomial(5, 4), ZX.monomial(15, 6))
        X = ZX.X
        self.assertEqual((X + 1) ** 3, ZX([1, 3, 3, 1]))

    def test_agrees_with_numeric_polynomial_class(self):
        QX = PolynomialRing(Q)
        rng = random.Random(3)
        for _ in range(20):
            a = [rng.randint(-5, 5) for _ in range(4)]
            b = [rng.randint(-5, 5) for _ in range(3)]
            self.assertEqual(list((QX(a) * QX(b)).coeffs), list((Polynomial(a) * Polynomial(b)).coeffs))


class TestDegreeAndZeroDivisors(unittest.TestCase):
    def test_degree_additive_over_domain(self):
        rng = random.Random(1)
        for PR in (PolynomialRing(Z), PolynomialRing(IntegersMod(7))):
            for _ in range(50):
                f, g = rand_poly(PR, rng), rand_poly(PR, rng)
                self.assertEqual((f * g).degree, f.degree + g.degree)

    def test_zero_divisors(self):
        Z6 = PolynomialRing(IntegersMod(6))
        a, b = Z6([0, 2]), Z6([0, 3])
        self.assertTrue((a * b).is_zero())
        self.assertLess((a * b).degree, a.degree + b.degree)
        self.assertFalse(Z6.is_domain)
        self.assertTrue(PolynomialRing(IntegersMod(5)).is_domain)

    def test_nonconstant_unit(self):
        Z4 = PolynomialRing(IntegersMod(4))
        u = Z4([1, 2])                              # 1 + 2X
        self.assertEqual(u * u, Z4.one)
        self.assertTrue(u.is_unit())
        self.assertEqual(u.inverse(), u)
        v = Z4([3, 2, 2])                           # 3 + 2X + 2X^2
        self.assertTrue(v.is_unit())
        self.assertEqual(v * v.inverse(), Z4.one)
        self.assertFalse(Z4([1, 1]).is_unit())      # 1 + X: X not nilpotent
        self.assertFalse(Z4([2]).is_unit())

    def test_units_over_domain_are_constants(self):
        ZX = PolynomialRing(Z)
        self.assertTrue(ZX([-1]).is_unit())
        self.assertFalse(ZX([1, 1]).is_unit())
        self.assertFalse(ZX([2]).is_unit())


class TestDivision(unittest.TestCase):
    def test_by_monic(self):
        ZX = PolynomialRing(Z)
        X = ZX.X
        f, g = 2 * X**4 - 3 * X + 7, X**2 + X - 1
        q, r = divmod(f, g)
        self.assertEqual(q * g + r, f)
        self.assertLess(r.degree, g.degree)

    def test_needs_unit_leading_coefficient(self):
        ZX = PolynomialRing(Z)
        with self.assertRaises(ValueError):
            divmod(ZX.X ** 2, ZX([1, 2]))
        Z5 = PolynomialRing(IntegersMod(5))          # 2 is a unit mod 5
        f, g = Z5([1, 0, 3, 4]), Z5([1, 2])
        q, r = divmod(f, g)
        self.assertEqual(q * g + r, f)
        with self.assertRaises(ZeroDivisionError):
            divmod(f, Z5.zero)

    def test_factor_theorem(self):
        # p(r) = 0  iff  (X - r) divides p
        Z7 = PolynomialRing(IntegersMod(7))
        p = Z7([6, 0, 0, 1])                         # X^3 - 1
        for r in range(7):
            self.assertEqual((p % (Z7.X - r)).is_zero(), p(r) == 0)


class TestFormalVsFunction(unittest.TestCase):
    def test_nonzero_polynomial_zero_function(self):
        for prime in (2, 3, 5):
            Fp = PolynomialRing(IntegersMod(prime))
            f = Fp.X ** prime - Fp.X                 # Fermat: r^p = r for all r
            self.assertFalse(f.is_zero())
            self.assertEqual(f.as_function(), (0,) * prime)

    def test_distinct_polynomials_same_function(self):
        Z2 = PolynomialRing(IntegersMod(2))
        self.assertNotEqual(Z2.X, Z2.X ** 2)
        self.assertEqual(Z2.X.as_function(), (Z2.X ** 2).as_function())


class TestDerivative(unittest.TestCase):
    def test_leibniz_rule(self):
        rng = random.Random(2)
        for PR in RINGS:
            for _ in range(10):
                f, g = rand_poly(PR, rng), rand_poly(PR, rng)
                self.assertEqual((f * g).derivative(), f.derivative() * g + f * g.derivative(), PR)

    def test_characteristic_p(self):
        Z3 = PolynomialRing(IntegersMod(3))
        self.assertTrue((Z3.X ** 3).derivative().is_zero())
        self.assertEqual((Z3.X ** 4).derivative(), Z3.X ** 3)


class TestEvaluation(unittest.TestCase):
    def test_homomorphism_commutative(self):
        rng = random.Random(4)
        for PR in (PolynomialRing(Z), PolynomialRing(IntegersMod(6))):
            R = PR.base
            for _ in range(20):
                f, g = rand_poly(PR, rng), rand_poly(PR, rng)
                r = rng.randint(-4, 4) if R.elements() is None else rng.choice(R.elements())
                r = R.coerce(r)
                self.assertEqual((f + g)(r), R.add(f(r), g(r)))
                self.assertEqual((f * g)(r), R.mul(f(r), g(r)))

    def test_composition(self):
        ZX = PolynomialRing(Z)
        X = ZX.X
        self.assertEqual((X**2 + 1)(X + 1), X**2 + 2 * X + 2)

    def test_noncommutative_X_is_central(self):
        M = MatrixRing(Z, 2)
        MX = PolynomialRing(M)
        rng = random.Random(5)
        for _ in range(10):
            f = rand_poly(MX, rng)
            self.assertEqual(MX.X * f, f * MX.X)
        A, B = ((0, 1), (0, 0)), ((0, 0), (1, 0))
        self.assertNotEqual(MX.monomial(A, 1) * MX.monomial(B, 0),
                            MX.monomial(B, 0) * MX.monomial(A, 1))

    def test_noncommutative_evaluation_not_homomorphism(self):
        M = MatrixRing(Z, 2)
        MX = PolynomialRing(M)
        A, B = ((0, 1), (0, 0)), ((0, 0), (1, 0))
        p, q = MX.X, MX.monomial(B, 0)
        self.assertNotEqual((p * q)(A), M.mul(p(A), q(A)))
        # evaluation at a central element (a scalar matrix) is multiplicative
        c = M.coerce(3)
        self.assertEqual((p * q)(c), M.mul(p(c), q(c)))


class TestNested(unittest.TestCase):
    def test_two_variables(self):
        ZX = PolynomialRing(Z)
        ZXY = PolynomialRing(ZX, "Y")
        X, Y = ZXY.coerce(ZX.X), ZXY.X
        s = (X + Y) ** 2
        self.assertEqual(s, X**2 + 2 * X * Y + Y**2)
        self.assertEqual(s[1], ZX([0, 2]))           # coefficient of Y is 2X in Z[X]
        self.assertEqual(X * Y, Y * X)


class TestSumAndProductFormulas(unittest.TestCase):
    """sum = sum_j (a_j + b_j) X^j ;  product = sum_{j=0}^{2n} (sum_{i=0}^{j} a_i b_(j-i)) X^j."""

    @staticmethod
    def literal(R, a, b):
        n = max(len(a), len(b)) - 1
        a = a + [R.zero] * (n + 1 - len(a))
        b = b + [R.zero] * (n + 1 - len(b))
        A = lambda k: a[k] if k <= n else R.zero
        B = lambda k: b[k] if k <= n else R.zero
        s = [R.add(a[j], b[j]) for j in range(n + 1)]
        p = []
        for j in range(2 * n + 1):
            c = R.zero
            for i in range(j + 1):
                c = R.add(c, R.mul(A(i), B(j - i)))
            p.append(c)
        return s, p

    def test_matches_literal_formulas(self):
        rng = random.Random(7)
        for PR in RINGS:
            R = PR.base
            for _ in range(15):
                f, g = rand_poly(PR, rng), rand_poly(PR, rng)
                a, b = list(f.coeffs) or [R.zero], list(g.coeffs) or [R.zero]
                s, p = self.literal(R, a, b)
                self.assertEqual(f + g, PR(s) if not isinstance(R, PolynomialRing) else Poly(PR, tuple(s)))
                self.assertEqual(f * g, PR(p) if not isinstance(R, PolynomialRing) else Poly(PR, tuple(p)))

    def test_worked_example(self):
        ZX = PolynomialRing(Z)
        f, g = ZX([1, 2, 3]), ZX([4, 5, 6])          # n = 2, so j runs 0..4
        # c_0 = 1*4, c_1 = 1*5+2*4, c_2 = 1*6+2*5+3*4, c_3 = 2*6+3*5, c_4 = 3*6
        self.assertEqual(f * g, ZX([4, 13, 28, 27, 18]))
        self.assertEqual(f + g, ZX([5, 7, 9]))
        self.assertIn("c_2 = 1*6 + 2*5 + 3*4 = 28", f.explain_product(g))

    def test_different_lengths_padded_with_zeros(self):
        ZX = PolynomialRing(Z)
        f, g = ZX([1, 1]), ZX([0, 0, 0, 2])          # n = 3 after padding
        self.assertEqual(f * g, ZX([0, 0, 0, 2, 2]))
        self.assertEqual(f + g, ZX([1, 1, 0, 2]))

    def test_top_coefficient_and_order(self):
        # c_2n = a_n b_n, and for non-commutative R the order a_i b_(j-i) matters
        M = MatrixRing(Z, 2)
        MX = PolynomialRing(M)
        A, B = ((0, 1), (0, 0)), ((0, 0), (1, 0))
        f, g = MX([M.one, A]), MX([M.one, B])
        self.assertEqual((f * g)[2], M.mul(A, B))
        self.assertNotEqual((f * g)[2], M.mul(B, A))


if __name__ == "__main__":
    unittest.main()
