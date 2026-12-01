import math
import unittest

from frenet import SpaceCurve, _cross, _dot, _norm, frenet_serret_rhs, integrate_frenet_serret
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


if __name__ == "__main__":
    unittest.main()
