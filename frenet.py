"""Frenet–Serret frame of a parametric space curve with polynomial components.

    r(t) = (x(t), y(t), z(t))

    T     = r' / |r'|                          unit tangent
    B     = (r' x r'') / |r' x r''|            unit binormal
    N     = B x T                              unit (principal) normal
    kappa = |r' x r''| / |r'|^3                curvature
    Tor   = ((r' x r'') . r''') / |r' x r''|^2 torsion

A 2D curve can be given with two components; z is taken as 0.

Frenet–Serret equations (derivatives with respect to arc length s):

    T' =  kappa N
    N' = -kappa T          + Tor B
    B' =          - Tor N

With respect to the parameter t each right-hand side is multiplied by the
speed |r'(t)|, since d/dt = |r'| d/ds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Number
from typing import Sequence

from polynomial import Polynomial

Vec = tuple[float, float, float]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a: Vec) -> float:
    return math.sqrt(_dot(a, a))


def _scale(a: Vec, s: float) -> Vec:
    return (a[0] * s, a[1] * s, a[2] * s)


@dataclass(frozen=True)
class FrenetFrame:
    t: float
    point: Vec
    T: Vec          # unit tangent
    N: Vec          # unit normal
    B: Vec          # unit binormal
    kappa: float    # curvature
    Tor: float      # torsion

    def __str__(self) -> str:
        f = lambda v: "(" + ", ".join(f"{c: .6g}" for c in v) + ")"
        return (f"t = {self.t}\n  r(t)  = {f(self.point)}\n  T     = {f(self.T)}\n"
                f"  N     = {f(self.N)}\n  B     = {f(self.B)}\n"
                f"  kappa = {self.kappa:.6g}\n  Tor   = {self.Tor:.6g}")


class SpaceCurve:
    """Parametric curve r(t) whose components are Polynomials (or constants)."""

    def __init__(self, x, y, z=0, tol: float = 1e-12):
        self.r = tuple(c if isinstance(c, Polynomial) else Polynomial([c]) for c in (x, y, z))
        self.d1 = tuple(c.derivative() for c in self.r)
        self.d2 = tuple(c.derivative() for c in self.d1)
        self.d3 = tuple(c.derivative() for c in self.d2)
        self.tol = tol

    @staticmethod
    def _at(comps: Sequence[Polynomial], t: Number) -> Vec:
        return tuple(float(c(t)) for c in comps)  # type: ignore[return-value]

    def position(self, t) -> Vec:
        return self._at(self.r, t)

    def velocity(self, t) -> Vec:
        return self._at(self.d1, t)

    def acceleration(self, t) -> Vec:
        return self._at(self.d2, t)

    def jerk(self, t) -> Vec:
        return self._at(self.d3, t)

    def speed(self, t) -> float:
        return _norm(self.velocity(t))

    # ---- individual quantities -----------------------------------------
    def tangent(self, t) -> Vec:
        v = self.velocity(t)
        s = _norm(v)
        if s < self.tol:
            raise ValueError(f"r'({t}) = 0: curve is singular, tangent undefined")
        return _scale(v, 1 / s)

    def curvature(self, t) -> float:
        v = self.velocity(t)
        s = _norm(v)
        if s < self.tol:
            raise ValueError(f"r'({t}) = 0: curve is singular, curvature undefined")
        return _norm(_cross(v, self.acceleration(t))) / s**3

    def _vxa(self, t) -> tuple[Vec, float]:
        vxa = _cross(self.velocity(t), self.acceleration(t))
        m = _norm(vxa)
        if m < self.tol:
            raise ValueError(f"r' x r'' = 0 at t={t}: curvature is zero, N/B/torsion undefined")
        return vxa, m

    def binormal(self, t) -> Vec:
        vxa, m = self._vxa(t)
        return _scale(vxa, 1 / m)

    def normal(self, t) -> Vec:
        return _cross(self.binormal(t), self.tangent(t))

    def torsion(self, t) -> float:
        vxa, m = self._vxa(t)
        return _dot(vxa, self.jerk(t)) / m**2

    # ---- everything at once --------------------------------------------
    def frame(self, t) -> FrenetFrame:
        T = self.tangent(t)
        B = self.binormal(t)
        return FrenetFrame(t=t, point=self.position(t), T=T, N=_cross(B, T), B=B,
                           kappa=self.curvature(t), Tor=self.torsion(t))

    def frame_derivatives(self, t, wrt: str = "s") -> tuple[Vec, Vec, Vec]:
        """(T', N', B') from the Frenet–Serret equations.

        wrt="s": derivatives with respect to arc length (the textbook form).
        wrt="t": derivatives with respect to the curve parameter t.
        """
        f = self.frame(t)
        dT, dN, dB = frenet_serret_rhs(f.T, f.N, f.B, f.kappa, f.Tor)
        if wrt == "s":
            return dT, dN, dB
        if wrt == "t":
            v = self.speed(t)
            return _scale(dT, v), _scale(dN, v), _scale(dB, v)
        raise ValueError("wrt must be 's' or 't'")


# ---- curvature of a graph y = f(x) ------------------------------------------
def graph_curvature(f: Polynomial, x: float, signed: bool = True) -> float:
    """Curvature of the graph y = f(x):

        kappa = y'' / (1 + (y')^2)^(3/2)

    signed=True keeps the sign of y'' (> 0 concave up, < 0 concave down);
    signed=False returns |kappa|, which equals SpaceCurve(x, f(x)).curvature.
    """
    d1, d2 = float(f.derivative()(x)), float(f.derivative(2)(x))
    k = d2 / (1 + d1 * d1) ** 1.5
    return k if signed else abs(k)


def radius_of_curvature(f: Polynomial, x: float) -> float:
    """1 / |kappa|; infinite where the graph is locally straight (y'' = 0)."""
    k = graph_curvature(f, x, signed=False)
    return math.inf if k == 0 else 1 / k


def center_of_curvature(f: Polynomial, x: float) -> tuple[float, float]:
    """Centre of the osculating circle at (x, f(x)):

        ( x - y'(1 + y'^2)/y'',  y + (1 + y'^2)/y'' )
    """
    y, d1, d2 = float(f(x)), float(f.derivative()(x)), float(f.derivative(2)(x))
    if d2 == 0:
        raise ValueError(f"y''({x}) = 0: curvature is zero, no osculating circle")
    w = (1 + d1 * d1) / d2
    return (x - d1 * w, y + w)


# ---- Frenet–Serret equations ------------------------------------------------
def _add(*vs: Vec) -> Vec:
    return (sum(v[0] for v in vs), sum(v[1] for v in vs), sum(v[2] for v in vs))


def frenet_serret_rhs(T: Vec, N: Vec, B: Vec, kappa: float, Tor: float) -> tuple[Vec, Vec, Vec]:
    """Right-hand side of the Frenet–Serret system:
    T' = kappa N,  N' = -kappa T + Tor B,  B' = -Tor N."""
    return (_scale(N, kappa),
            _add(_scale(T, -kappa), _scale(B, Tor)),
            _scale(N, -Tor))


@dataclass(frozen=True)
class FrenetSample:
    s: float
    point: Vec
    T: Vec
    N: Vec
    B: Vec


def integrate_frenet_serret(kappa, Tor, s_end: float, steps: int = 1000,
                            r0: Vec = (0.0, 0.0, 0.0), T0: Vec = (1.0, 0.0, 0.0),
                            N0: Vec = (0.0, 1.0, 0.0), B0: Vec = (0.0, 0.0, 1.0)
                            ) -> list[FrenetSample]:
    """Reconstruct a unit-speed curve from its curvature and torsion.

    Integrates r' = T together with the Frenet–Serret equations from s=0 to
    s=s_end using classical RK4. kappa and Tor may be constants or callables
    of the arc length s. By the fundamental theorem of space curves the result
    is unique once the starting point and orthonormal frame are fixed.
    """
    k = kappa if callable(kappa) else (lambda s, c=kappa: c)
    tau = Tor if callable(Tor) else (lambda s, c=Tor: c)

    def deriv(s, state):
        r, T, N, B = state
        dT, dN, dB = frenet_serret_rhs(T, N, B, k(s), tau(s))
        return (T, dT, dN, dB)

    def step(state, d, h):
        return tuple(_add(x, _scale(dx, h)) for x, dx in zip(state, d))

    h = s_end / steps
    state = (tuple(map(float, r0)), tuple(map(float, T0)),
             tuple(map(float, N0)), tuple(map(float, B0)))
    out = [FrenetSample(0.0, *state)]
    s = 0.0
    for _ in range(steps):
        k1 = deriv(s, state)
        k2 = deriv(s + h / 2, step(state, k1, h / 2))
        k3 = deriv(s + h / 2, step(state, k2, h / 2))
        k4 = deriv(s + h, step(state, k3, h))
        state = tuple(
            _add(x, _scale(_add(a, _scale(b, 2), _scale(c, 2), d), h / 6))
            for x, a, b, c, d in zip(state, k1, k2, k3, k4))
        s += h
        out.append(FrenetSample(s, *state))
    return out


if __name__ == "__main__":
    x = Polynomial.x()
    # Twisted cubic r(t) = (t, t^2, t^3)
    c = SpaceCurve(x, x**2, x**3)
    for t in (0, 1):
        print(c.frame(t), "\n")

    dT, dN, dB = c.frame_derivatives(1)
    print("Frenet–Serret at t = 1 (d/ds):")
    print("  T' =  kappa N         =", tuple(round(v, 6) for v in dT))
    print("  N' = -kappa T + Tor B =", tuple(round(v, 6) for v in dN))
    print("  B' = -Tor N           =", tuple(round(v, 6) for v in dB), "\n")

    # Reconstruct a helix from constant kappa = 1, Tor = 0.5 over one turn.
    kap, tor = 1.0, 0.5
    w = math.hypot(kap, tor)
    path = integrate_frenet_serret(kap, tor, 2 * math.pi / w, steps=2000)
    print(f"Helix from kappa={kap}, Tor={tor}: radius {kap / w**2:.6f}, "
          f"rise per turn {2 * math.pi * tor / w**2:.6f}")
    print("  end point after one turn:", tuple(round(v, 6) for v in path[-1].point))
