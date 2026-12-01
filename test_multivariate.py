import itertools
import random
import unittest

from multivariate import (chain_stabilization, content, coprime, from_terms, gauss_lemma_holds,
                          gcd, groebner_basis, in_ideal, lcm, polynomial_ring, reduce,
                          same_ideal, total_degree)
from polyring import Integers, IntegersMod, PolynomialRing, Rationals

Z, Q = Integers(), Rationals()


def rand_poly(ring, gens, rng, terms=4, max_exp=2, coeff=3):
    p = ring.zero
    for _ in range(rng.randint(1, terms)):
        m = ring.one * rng.randint(-coeff, coeff)
        for x in gens:
            m = m * x ** rng.randint(0, max_exp)
        p = p + m
    return p


class TestConstruction(unittest.TestCase):
    def test_inductive_tower(self):
        R, (X, Y, W) = polynomial_ring(Z, "X Y W")
        self.assertEqual(R.vars, ("X", "Y", "W"))
        self.assertIsInstance(R.base, PolynomialRing)
        self.assertEqual(R.base.vars, ("X", "Y"))         # R[X,Y,W] = (R[X,Y])[W]
        self.assertEqual(R.base.base.vars, ("X",))
        self.assertEqual(R.base.base.base, Z)
        self.assertEqual(R.coeff_ring, Z)
        self.assertEqual(repr(R), "Z[X, Y, W]")

    def test_coefficients_are_one_level_down(self):
        R, (X, Y, W) = polynomial_ring(Z, "X Y W")
        p = X * W**2 + Y * W + X * Y
        self.assertEqual(p.degree, 2)                      # degree in the last variable W
        self.assertEqual(p[2], R.base.coerce(R.base.base.X))   # coefficient of W^2 is X
        self.assertEqual(total_degree(p), 3)

    def test_indeterminates_distinct_and_commuting(self):
        with self.assertRaises(ValueError):
            polynomial_ring(Z, "X Y X")
        R, gens = polynomial_ring(Z, "A B C D")
        for u, v in itertools.combinations(gens, 2):
            self.assertEqual(u * v, v * u)
            self.assertNotEqual(u, v)

    def test_terms_roundtrip(self):
        R, gens = polynomial_ring(Z, "X Y Z")
        rng = random.Random(0)
        for _ in range(30):
            p = rand_poly(R, gens, rng)
            self.assertEqual(from_terms(R, p.terms()), p)

    def test_ring_axioms(self):
        rng = random.Random(1)
        R, gens = polynomial_ring(IntegersMod(6), "X Y")
        ps = [rand_poly(R, gens, rng) for _ in range(5)]
        for f, g, h in itertools.product(ps, repeat=3):
            self.assertEqual((f * g) * h, f * (g * h))
            self.assertEqual(f * (g + h), f * g + f * h)
            self.assertEqual(f * g, g * f)

    def test_display(self):
        R, (X, Y) = polynomial_ring(Q, "X Y")
        self.assertEqual(repr((X + Y) ** 2), "X^2 + 2*X*Y + Y^2")
        self.assertEqual(repr(Y**2 - Q.coerce("1/2")), "Y^2 - 1/2")


class TestGaussianDomain(unittest.TestCase):
    """K[X1..Xn] and Z[X1..Xn] are UFDs: gcds exist and Gauss's lemma holds."""

    def test_gauss_lemma(self):
        rng = random.Random(2)
        for names in ("X", "X Y", "X Y W"):
            R, gens = polynomial_ring(Z, names)
            for _ in range(15):
                f, g = rand_poly(R, gens, rng), rand_poly(R, gens, rng)
                if f.is_zero() or g.is_zero():
                    continue
                self.assertTrue(gauss_lemma_holds(f, g), (f, g))

    def test_content_in_lower_ring(self):
        R, (X, Y) = polynomial_ring(Z, "X Y")
        p = (2 * X + 4) * Y**2 + (6 * X**2 + 12 * X) * Y
        self.assertEqual(content(p), R.base.coerce(2 * R.base.X + 4))   # 2(X + 2) in Z[X]

    def test_gcd_recovers_common_factor(self):
        rng = random.Random(3)
        for K, names in ((Z, "X Y"), (Q, "X Y W"), (IntegersMod(5), "X Y")):
            R, gens = polynomial_ring(K, names)
            for _ in range(8):
                h = rand_poly(R, gens, rng, terms=3)
                f, g = rand_poly(R, gens, rng, terms=3), rand_poly(R, gens, rng, terms=3)
                if h.is_zero() or f.is_zero() or g.is_zero():
                    continue
                d = gcd(f * h, g * h)
                self.assertTrue(R.divides(d, f * h) and R.divides(d, g * h))
                self.assertTrue(R.divides(R.normalize(h), d))           # h | gcd
                self.assertEqual(d, R.normalize(R.exact_div(d, R.one)))  # normalized
                self.assertEqual(R.exact_div(d, R.normalize(h)), gcd(f, g))

    def test_gcd_lcm_product(self):
        R, (X, Y) = polynomial_ring(Z, "X Y")
        f = (X - Y) ** 2 * (X + 1)
        g = (X - Y) * (Y**2 + 2)
        self.assertEqual(R.normalize(gcd(f, g) * lcm(f, g)), R.normalize(f * g))
        self.assertTrue(coprime(X + 1, Y**2 + 2))

    def test_integer_content_matters_over_Z_not_Q(self):
        RZ, (X, Y) = polynomial_ring(Z, "X Y")
        self.assertEqual(gcd(2 * X + 2 * Y, 4 * X + 4 * Y), 2 * X + 2 * Y)
        RQ, (x, y) = polynomial_ring(Q, "X Y")
        self.assertEqual(gcd(2 * x + 2 * y, 4 * x + 4 * y), x + y)   # constants are units

    def test_not_a_ufd_without_domain(self):
        # Over Z/4 (not a domain) factorization is not unique: X^2 = (X + 2)^2
        R4 = PolynomialRing(IntegersMod(4))
        X = R4.X
        self.assertEqual(X * X, (X + 2) * (X + 2))
        self.assertNotEqual(X, X + 2)


class TestHilbertBasis(unittest.TestCase):
    def setUp(self):
        self.R, (self.X, self.Y) = polynomial_ring(Q, "X Y")

    def test_infinite_generating_set_has_finite_basis(self):
        X, Y = self.X, self.Y
        gens = [X**k - Y**k for k in range(1, 9)]
        self.assertEqual(groebner_basis(gens), [X - Y])
        self.assertTrue(same_ideal(gens, [X - Y]))
        self.assertTrue(in_ideal(X**20 - Y**20, [X - Y]))

    def test_groebner_basis_property(self):
        # every S-polynomial reduces to 0, and membership is decided by reduction
        X, Y = self.X, self.Y
        F = [X**2 * Y - 1, X * Y**2 - X]
        G = groebner_basis(F)
        for f in F:
            self.assertTrue(reduce(f, G).is_zero())
        rng = random.Random(4)
        for _ in range(10):
            a, b = rand_poly(self.R, (X, Y), rng), rand_poly(self.R, (X, Y), rng)
            self.assertTrue(in_ideal(a * F[0] + b * F[1], F))
        self.assertFalse(in_ideal(X + Y, F))

    def test_orders_give_same_ideal(self):
        X, Y = self.X, self.Y
        F = [X**2 + Y**2 - 1, X - Y]
        lex, grev = groebner_basis(F, "lex"), groebner_basis(F, "grevlex")
        for g in lex:
            self.assertTrue(reduce(g, grev, "grevlex").is_zero())
        for g in grev:
            self.assertTrue(reduce(g, lex, "lex").is_zero())
        self.assertEqual(lex[-1], Y**2 - Q.coerce("1/2"))    # elimination: lex isolates Y

    def test_ascending_chain_stabilizes(self):
        X, Y = self.X, self.Y
        chain = [X**(5 - k) * Y**k for k in range(6)] + \
                [X**3 * Y**3 + Y**7, X**2 * Y**4 - 5 * X**6, X**9 + Y**9]
        steps = chain_stabilization(chain)
        self.assertEqual(steps, [True] * 6 + [False] * 3)

    def test_chain_in_more_variables_grows_with_n(self):
        # (X1) ⊊ (X1, X2) ⊊ ... ⊊ (X1, ..., Xn): n strict steps -- finite for each n,
        # which is why infinitely many variables would break Noetherianity.
        for n in (2, 4, 6):
            R, gens = polynomial_ring(Q, [f"X{i}" for i in range(1, n + 1)])
            self.assertEqual(chain_stabilization(list(gens)), [True] * n)

    def test_needs_field_for_groebner(self):
        R, (X, Y) = polynomial_ring(Z, "X Y")
        with self.assertRaises(ValueError):
            groebner_basis([X, Y])

    def test_finite_field(self):
        R, (X, Y) = polynomial_ring(IntegersMod(3), "X Y")
        # X^3 - X vanishes on F_3 but is not in (X*Y): membership is formal
        self.assertFalse(in_ideal(X**3 - X, [X * Y]))
        self.assertTrue(in_ideal(X**3 * Y - X * Y, [X * Y]))


if __name__ == "__main__":
    unittest.main()
