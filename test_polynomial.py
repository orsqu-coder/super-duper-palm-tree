import unittest
from fractions import Fraction

from polynomial import Polynomial as P


class TestPolynomial(unittest.TestCase):
    def setUp(self):
        self.x = P.x()

    def test_normalization_and_degree(self):
        self.assertEqual(P([1, 2, 0, 0]).coeffs, (1, 2))
        self.assertEqual(P([0, 0]).degree, -1)
        self.assertEqual(P([5]).degree, 0)
        self.assertEqual(P([1, 0, 3]).degree, 2)

    def test_str(self):
        self.assertEqual(str(P([5, -2, 0, 3])), "3x^3 - 2x + 5")
        self.assertEqual(str(P([0, -1])), "-x")
        self.assertEqual(str(P([])), "0")
        self.assertEqual(str(P([Fraction(1, 2), 1])), "x + (1/2)")

    def test_eval(self):
        p = 3 * self.x**3 - 2 * self.x + 5
        self.assertEqual(p(2), 25)
        self.assertEqual(p(0), 5)

    def test_arithmetic(self):
        a, b = P([1, 1]), P([-1, 1])
        self.assertEqual(a + b, P([0, 2]))
        self.assertEqual(a - b, 2)
        self.assertEqual(a * b, P([-1, 0, 1]))
        self.assertEqual(a**3, P([1, 3, 3, 1]))
        self.assertEqual(1 - a, P([0, -1]))

    def test_division(self):
        p = P.from_roots([1, 2, 3])
        q, r = divmod(p, self.x - 1)
        self.assertEqual(r, 0)
        self.assertEqual(q, P.from_roots([2, 3]))
        q, r = divmod(P([1, 0, 1]), P([0, 2]))
        self.assertEqual(q * P([0, 2]) + r, P([1, 0, 1]))
        self.assertEqual(q, P([0, Fraction(1, 2)]))
        with self.assertRaises(ZeroDivisionError):
            divmod(p, P([0]))

    def test_calculus(self):
        p = P([5, -2, 0, 3])
        self.assertEqual(p.derivative(), P([-2, 0, 9]))
        self.assertEqual(p.derivative(4), 0)
        self.assertEqual(p.integral().derivative(), p)

    def test_compose_and_gcd(self):
        p = self.x**2 + 1
        self.assertEqual(p.compose(self.x + 1), P([2, 2, 1]))
        a = P.from_roots([1, 2, 3])
        b = P.from_roots([2, 3, 4])
        self.assertEqual(P.gcd(a, b), P.from_roots([2, 3]))

    def test_roots(self):
        roots = sorted(P.from_roots([1, -2, 3.5]).roots(), key=lambda z: z.real)
        for got, want in zip(roots, [-2, 1, 3.5]):
            self.assertAlmostEqual(got, want, places=9)
        cr = P([1, 0, 1]).roots()
        self.assertEqual(sorted(z.imag for z in cr), [-1, 1])


if __name__ == "__main__":
    unittest.main()
