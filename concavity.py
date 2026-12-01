"""Concavity of polynomials (via f'') and of arbitrary functions (via chords).

Second-derivative view
    concave down : f' decreasing as x increases  <=>  f'' <= 0  (f'' < 0 is sufficient)
    concave up   : f' increasing as x increases  <=>  f'' >= 0  (f'' > 0 is sufficient)
    For a polynomial, f'' <= 0 on an interval with f'' not identically 0 gives
    *strict* concavity, because the zeros of f'' are isolated (e.g. -x^4 at 0).

Chord (Jensen) view, for x != y in a vector ("abstract") space and t in (0, 1):
    t f(x) + (1-t) f(y) <  f(t x + (1-t) y)   strictly concave (concave down)
    t f(x) + (1-t) f(y) >  f(t x + (1-t) y)   strictly convex  (concave up)
    t f(x) + (1-t) f(y) =  f(t x + (1-t) y)   for all x, y, t  <=>  f is affine
At t = 0 or t = 1 both sides are always equal, so those endpoints say nothing.
"""

from __future__ import annotations

import itertools
import math
from typing import Callable, Iterable, Sequence

from polynomial import Polynomial

UP, DOWN, AFFINE, NEITHER = "concave up", "concave down", "affine", "neither"


# ---- second-derivative view (polynomials) -----------------------------------
def concavity_at(p: Polynomial, x: float, tol: float = 1e-12) -> str:
    """Sign of p''(x): 'concave up', 'concave down', or 'flat' (p''(x) = 0)."""
    v = p.derivative(2)(x)
    return UP if v > tol else DOWN if v < -tol else "flat"


def _real_roots(q: Polynomial, imag_tol: float = 1e-7) -> list[float]:
    roots = sorted({round(r.real, 9) for r in q.roots() if abs(r.imag) < imag_tol})
    return [float(r) for r in roots]


def concavity_intervals(p: Polynomial) -> list[tuple[float, float, str]]:
    """Split the real line into maximal intervals of constant concavity.

    Returns [(a, b, 'concave up' | 'concave down' | 'affine'), ...] with
    a = -inf for the first interval and b = inf for the last.
    """
    d2 = p.derivative(2)
    if d2.is_zero():
        return [(-math.inf, math.inf, AFFINE)]
    cuts = _real_roots(d2)
    edges = [-math.inf, *cuts, math.inf]
    out: list[tuple[float, float, str]] = []
    for a, b in zip(edges, edges[1:]):
        mid = (a + b) / 2 if math.isfinite(a) and math.isfinite(b) else \
              (b - 1 if math.isfinite(b) else a + 1 if math.isfinite(a) else 0.0)
        kind = UP if d2(mid) > 0 else DOWN
        if out and out[-1][2] == kind:           # even-multiplicity root: no change
            out[-1] = (out[-1][0], b, kind)
        else:
            out.append((a, b, kind))
    return out


def inflection_points(p: Polynomial) -> list[float]:
    """x-values where concavity actually changes (p'' changes sign)."""
    return [b for _, b, _ in concavity_intervals(p)[:-1]]


def classify(p: Polynomial, a: float = -math.inf, b: float = math.inf) -> str:
    """Strict concavity of p on [a, b]: 'concave up', 'concave down', 'affine' or 'neither'."""
    if a > b:
        raise ValueError("need a <= b")
    if p.derivative(2).is_zero():
        return AFFINE
    kinds = {k for lo, hi, k in concavity_intervals(p) if hi > a and lo < b}
    if a == b:  # single point: interval containing it
        kinds = {k for lo, hi, k in concavity_intervals(p) if lo <= a <= hi}
    return kinds.pop() if len(kinds) == 1 else NEITHER


# ---- chord (Jensen) view: any function on a vector space --------------------
def lerp(x, y, t: float):
    """t*x + (1-t)*y for numbers, Polynomials, or tuples/lists (componentwise)."""
    if isinstance(x, (tuple, list)):
        return type(x)(lerp(a, b, t) for a, b in zip(x, y))
    return t * x + (1 - t) * y


def chord_compare(f: Callable, x, y, t: float, tol: float = 1e-12) -> str:
    """Compare  t f(x) + (1-t) f(y)  with  f(t x + (1-t) y).

    Returns '<' (concave-down chord), '>' (concave-up chord) or '='.
    """
    chord = t * f(x) + (1 - t) * f(y)
    value = f(lerp(x, y, t))
    diff = chord - value
    return "<" if diff < -tol else ">" if diff > tol else "="


def chord_classify(f: Callable, points: Sequence, ts: Iterable[float] = (0.25, 0.5, 0.75),
                   tol: float = 1e-12) -> str:
    """Classify f from the chord inequality over all pairs of distinct sample points.

    A sampled test: it can disprove concavity (one counterexample suffices) but
    only gives evidence for it. Endpoints t = 0, 1 are skipped as uninformative.
    """
    ts = [t for t in ts if 0 < t < 1]
    seen = {chord_compare(f, x, y, t, tol)
            for x, y in itertools.combinations(points, 2) if x != y for t in ts}
    if seen == {"<"}:
        return DOWN
    if seen == {">"}:
        return UP
    if seen == {"="}:
        return AFFINE
    if seen <= {"<", "="}:
        return DOWN + " (not strict)"
    if seen <= {">", "="}:
        return UP + " (not strict)"
    return NEITHER


if __name__ == "__main__":
    x = Polynomial.x()
    p = x**3 - 3 * x                       # p'' = 6x
    print("p(x) =", p, "  p''(x) =", p.derivative(2))
    for lo, hi, k in concavity_intervals(p):
        print(f"  ({lo}, {hi}): {k}")
    print("  inflection points:", inflection_points(p))
    print("  concavity at x=-1:", concavity_at(p, -1), "| at x=2:", concavity_at(p, 2))

    q = -x**4
    print("\nq(x) =", q, " q''(0) =", q.derivative(2)(0), "->", classify(q))

    print("\nChord test  t f(x) + (1-t) f(y)  vs  f(t x + (1-t) y), x=-1, y=2, t=0.5:")
    for name, f in [("-x^2", lambda v: -v * v), ("x^2", lambda v: v * v),
                    ("3x+1", lambda v: 3 * v + 1)]:
        print(f"  {name:5}: {chord_compare(f, -1, 2, 0.5)}")

    norm = lambda v: math.hypot(*v)                     # convex on R^2
    neg_sq = lambda v: -(v[0] ** 2 + v[1] ** 2)         # strictly concave on R^2
    pts = [(0, 0), (1, 2), (-3, 1), (2, -2)]
    print("\nOn R^2:  -|v|^2 ->", chord_classify(neg_sq, pts), "|  |v| ->", chord_classify(norm, pts))
