"""Frenet–Serret frame of a parametric space curve with polynomial components.

    r(t) = (x(t), y(t), z(t))

    T     = r' / |r'|                          unit tangent
    B     = (r' x r'') / |r' x r''|            unit binormal
    N     = B x T                              unit (principal) normal
    kappa = |r' x r''| / |r'|^3                curvature
    Tor   = ((r' x r'') . r''') / |r' x r''|^2 torsion

A 2D curve can be given with two components; z is taken as 0.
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


if __name__ == "__main__":
    x = Polynomial.x()
    # Twisted cubic r(t) = (t, t^2, t^3)
    c = SpaceCurve(x, x**2, x**3)
    for t in (0, 1):
        print(c.frame(t), "\n")
