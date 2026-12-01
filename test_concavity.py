import math
import unittest

from concavity import (AFFINE, DOWN, NEITHER, UP, chord_classify, chord_compare, classify,
                       concavity_at, concavity_intervals, inflection_points, lerp)
from polynomial import Polynomial

x = Polynomial.x()


class TestSecondDerivative(unittest.TestCase):
    def test_concavity_at(self):
        self.assertEqual(concavity_at(-x**2, 5), DOWN)
        self.assertEqual(concavity_at(x**2, 5), UP)
        self.assertEqual(concavity_at(x**3, 0), "flat")

    def test_derivative_monotonic_matches_second_derivative(self):
        # concave down <=> f' decreasing; concave up <=> f' increasing
        p = x**3 - 3 * x
        d1 = p.derivative()
        self.assertGreater(d1(-2), d1(-1))   # x < 0: f' decreasing, concave down
        self.assertLess(d1(1), d1(2))        # x > 0: f' increasing, concave up
        self.assertEqual(concavity_at(p, -1.5), DOWN)
        self.assertEqual(concavity_at(p, 1.5), UP)

    def test_intervals_and_inflection(self):
        ivs = concavity_intervals(x**3 - 3 * x)
        self.assertEqual([k for *_, k in ivs], [DOWN, UP])
        self.assertAlmostEqual(ivs[0][1], 0)
        self.assertEqual(inflection_points(x**3 - 3 * x), [0.0])

        p = x**4 - 6 * x**2                  # p'' = 12x^2 - 12, inflections at ±1
        self.assertEqual([k for *_, k in concavity_intervals(p)], [UP, DOWN, UP])
        self.assertEqual([round(v, 9) for v in inflection_points(p)], [-1, 1])

    def test_even_multiplicity_is_not_inflection(self):
        self.assertEqual(inflection_points(x**4), [])
        self.assertEqual(concavity_intervals(-x**4), [(-math.inf, math.inf, DOWN)])

    def test_classify(self):
        self.assertEqual(classify(-x**4), DOWN)     # strict despite q''(0) = 0
        self.assertEqual(classify(3 * x + 1), AFFINE)
        self.assertEqual(classify(x**3), NEITHER)
        self.assertEqual(classify(x**3, 0.5, 4), UP)
        self.assertEqual(classify(x**3, -4, -0.5), DOWN)


class TestChord(unittest.TestCase):
    def test_strict_inequalities(self):
        self.assertEqual(chord_compare(lambda v: -v * v, -1, 2, 0.3), "<")
        self.assertEqual(chord_compare(lambda v: v * v, -1, 2, 0.3), ">")

    def test_equality_for_affine(self):
        f = lambda v: 3 * v + 1
        for t in (0.1, 0.5, 0.9):
            self.assertEqual(chord_compare(f, -4, 7, t), "=")

    def test_endpoints_always_equal(self):
        f = lambda v: -v * v
        self.assertEqual(chord_compare(f, -1, 2, 0), "=")
        self.assertEqual(chord_compare(f, -1, 2, 1), "=")

    def test_polynomial_chord_agrees_with_second_derivative(self):
        pts = [-3, -1.5, -0.2, 0.4, 2, 3.7]
        for p in (-x**4, x**2 + x, -2 * x**2 + 5 * x - 1, 4 * x - 2):
            self.assertEqual(chord_classify(p, pts), classify(p))
        self.assertEqual(chord_classify(x**3, pts), NEITHER)

    def test_vector_space(self):
        pts = [(0, 0), (1, 2), (-3, 1), (2, -2)]
        self.assertEqual(chord_classify(lambda v: -(v[0] ** 2 + v[1] ** 2), pts), DOWN)
        self.assertEqual(chord_classify(lambda v: 2 * v[0] - v[1] + 5, pts), AFFINE)
        # a norm is convex but linear along rays through 0, so not strictly
        self.assertEqual(chord_classify(lambda v: math.hypot(*v), [(0, 0), (1, 1), (2, 2)]),
                         AFFINE)
        self.assertTrue(chord_classify(lambda v: math.hypot(*v), pts).startswith(UP))

    def test_lerp_on_polynomials(self):
        # points of the "abstract space" can be polynomials themselves
        self.assertEqual(lerp(x**2, Polynomial([2]), 0.5), Polynomial([1, 0, 0.5]))


if __name__ == "__main__":
    unittest.main()
