import math
import unittest

from frenet import SpaceCurve, _cross, _dot, _norm
from polynomial import Polynomial

x = Polynomial.x()


class TestFrenet(unittest.TestCase):
    def assertVec(self, got, want, places=9):
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, places=places)

    def test_twisted_cubic_at_origin(self):
        f = SpaceCurve(x, x**2, x**3).frame(0)
        self.assertVec(f.T, (1, 0, 0))
        self.assertVec(f.N, (0, 1, 0))
        self.assertVec(f.B, (0, 0, 1))
        self.assertAlmostEqual(f.kappa, 2)
        self.assertAlmostEqual(f.Tor, 3)

    def test_twisted_cubic_at_one(self):
        # r'=(1,2,3), r''=(0,2,6), r'''=(0,0,6), r'xr''=(6,-6,2)
        f = SpaceCurve(x, x**2, x**3).frame(1)
        self.assertAlmostEqual(f.kappa, math.sqrt(76) / 14**1.5)
        self.assertAlmostEqual(f.Tor, 12 / 76)
        self.assertVec(f.B, tuple(c / math.sqrt(76) for c in (6, -6, 2)))

    def test_frame_is_right_handed_orthonormal(self):
        c = SpaceCurve(x**3 - x, 2 * x**2 + 1, x**4 - 3 * x)
        for t in (-1.3, 0.2, 0.7, 2.5):
            f = c.frame(t)
            for v in (f.T, f.N, f.B):
                self.assertAlmostEqual(_norm(v), 1)
            self.assertAlmostEqual(_dot(f.T, f.N), 0)
            self.assertAlmostEqual(_dot(f.T, f.B), 0)
            self.assertAlmostEqual(_dot(f.N, f.B), 0)
            self.assertVec(_cross(f.T, f.N), f.B)

    def test_planar_curve_has_zero_torsion(self):
        f = SpaceCurve(x, x**2).frame(0)  # parabola y = x^2
        self.assertAlmostEqual(f.kappa, 2)
        self.assertAlmostEqual(f.Tor, 0)
        self.assertVec(f.B, (0, 0, 1))

    def test_line_has_zero_curvature(self):
        c = SpaceCurve(2 * x + 1, -x, 3 * x)
        self.assertAlmostEqual(c.curvature(5), 0)
        with self.assertRaises(ValueError):
            c.normal(5)
        with self.assertRaises(ValueError):
            c.torsion(5)

    def test_singular_point(self):
        c = SpaceCurve(x**2, x**3)  # cusp at t=0
        with self.assertRaises(ValueError):
            c.tangent(0)


if __name__ == "__main__":
    unittest.main()
