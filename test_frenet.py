import math
import unittest

from concavity import DOWN, UP, concavity_at
from frenet import (SpaceCurve, _cross, _dot, _norm, center_of_curvature, frenet_serret_rhs,
                    graph_curvature, integrate_frenet_serret, radius_of_curvature)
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

    def test_frenet_serret_matches_finite_differences(self):
        c = SpaceCurve(x**3 - x, 2 * x**2 + 1, x**4 - 3 * x)
        h = 1e-6
        for t in (-1.3, 0.2, 0.7, 2.5):
            fp, fm = c.frame(t + h), c.frame(t - h)
            v = c.speed(t)
            dT, dN, dB = c.frame_derivatives(t)          # d/ds
            for got, a, b in ((dT, fp.T, fm.T), (dN, fp.N, fm.N), (dB, fp.B, fm.B)):
                fd = tuple((p - m) / (2 * h) / v for p, m in zip(a, b))
                self.assertVec(got, fd, places=5)
            dTt, _, _ = c.frame_derivatives(t, wrt="t")
            self.assertVec(dTt, tuple(d * v for d in dT))

    def test_twisted_cubic_equations_at_origin(self):
        dT, dN, dB = SpaceCurve(x, x**2, x**3).frame_derivatives(0)
        self.assertVec(dT, (0, 2, 0))    # kappa N = 2(0,1,0)
        self.assertVec(dN, (-2, 0, 3))   # -kappa T + Tor B
        self.assertVec(dB, (0, -3, 0))   # -Tor N

    def test_rhs_is_skew_symmetric(self):
        # d/ds (T.N) = T'.N + T.N' = kappa - kappa = 0, etc.
        T, N, B = (1, 0, 0), (0, 1, 0), (0, 0, 1)
        dT, dN, dB = frenet_serret_rhs(T, N, B, 1.7, -0.4)
        self.assertAlmostEqual(_dot(dT, N) + _dot(T, dN), 0)
        self.assertAlmostEqual(_dot(dN, B) + _dot(N, dB), 0)
        self.assertAlmostEqual(_dot(dT, B) + _dot(T, dB), 0)

    def test_reconstruct_circle(self):
        # kappa = 1, Tor = 0 -> unit circle; half a turn ends at (0, 2, 0).
        end = integrate_frenet_serret(1.0, 0.0, math.pi, steps=2000)[-1]
        self.assertVec(end.point, (0, 2, 0), places=8)
        self.assertVec(end.T, (-1, 0, 0), places=8)

    def test_reconstruct_helix(self):
        k, tau = 1.0, 0.5
        w = math.hypot(k, tau)
        path = integrate_frenet_serret(k, tau, 2 * math.pi / w, steps=2000)
        axis = (tau / w, 0, k / w)                     # Darboux vector direction
        radius = k / w**2
        for smp in path[::100]:
            for v in (smp.T, smp.N, smp.B):
                self.assertAlmostEqual(_norm(v), 1, places=9)
            # constant distance from the helix axis through the centre r0 + radius N0
            rel = tuple(p - c for p, c in zip(smp.point, (0, radius, 0)))
            along = _dot(rel, axis)
            perp = _norm(tuple(r - along * a for r, a in zip(rel, axis)))
            self.assertAlmostEqual(perp, radius, places=8)
        # after one full turn: displaced by the pitch along the axis, frame restored
        pitch = 2 * math.pi * tau / w**2
        self.assertVec(path[-1].point, tuple(pitch * a for a in axis), places=8)
        self.assertVec(path[-1].T, (1, 0, 0), places=8)

    def test_zero_torsion_stays_planar(self):
        # Varying kappa(s) with Tor = 0: B' = -Tor N = 0, so B is fixed and the curve is planar.
        path = integrate_frenet_serret(lambda s: 1 / (1 + s * s), 0.0, 3.0, steps=500)
        for smp in path:
            self.assertVec(smp.B, (0, 0, 1))
            self.assertAlmostEqual(smp.point[2], 0)


class TestGraphCurvature(unittest.TestCase):
    def test_parabola(self):
        p = x**2                               # y' = 2x, y'' = 2
        self.assertAlmostEqual(graph_curvature(p, 0), 2)
        self.assertAlmostEqual(graph_curvature(p, 1), 2 / 5**1.5)
        self.assertAlmostEqual(graph_curvature(-p, 1), -2 / 5**1.5)
        self.assertAlmostEqual(graph_curvature(-p, 1, signed=False), 2 / 5**1.5)

    def test_line_has_zero_curvature(self):
        self.assertEqual(graph_curvature(3 * x + 1, 7), 0)
        self.assertEqual(radius_of_curvature(3 * x + 1, 7), math.inf)
        with self.assertRaises(ValueError):
            center_of_curvature(3 * x + 1, 7)

    def test_matches_space_curve_formula(self):
        # |r' x r''| / |r'|^3 for r(t) = (t, f(t), 0) reduces to |y''| / (1 + y'^2)^(3/2)
        for f in (x**3 - 3 * x, -x**4 + 2 * x, 0.5 * x**2 - x):
            c = SpaceCurve(x, f)
            for t in (-1.2, 0.3, 1.7):
                self.assertAlmostEqual(graph_curvature(f, t, signed=False), c.curvature(t))

    def test_sign_matches_concavity(self):
        f = x**3 - 3 * x
        for t, want in ((-2, DOWN), (-0.5, DOWN), (0.5, UP), (2, UP)):
            k = graph_curvature(f, t)
            self.assertEqual(UP if k > 0 else DOWN, want)
            self.assertEqual(concavity_at(f, t), want)
        self.assertEqual(graph_curvature(f, 0), 0)   # inflection point

    def test_osculating_circle(self):
        self.assertEqual(center_of_curvature(x**2, 0), (0, 0.5))
        self.assertAlmostEqual(radius_of_curvature(x**2, 0), 0.5)
        # centre lies at distance R from the point, along the normal direction
        f = x**3 - 3 * x
        for t in (-1.5, 0.8, 2.0):
            cx, cy = center_of_curvature(f, t)
            self.assertAlmostEqual(math.hypot(cx - t, cy - f(t)), radius_of_curvature(f, t))


if __name__ == "__main__":
    unittest.main()
