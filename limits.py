"""Epsilon-delta limits for f(x) = (x - a)^alpha and for polynomials.

Definition: lim_{x->P} f(x) = L  means
    for every eps > 0 there is a delta > 0 such that
    |f(x) - L| < eps  for all x in the domain with  0 < |x - P| < delta.
(x = P itself is excluded: the limit does not depend on f(P).)

For f(x) = (x - a)^alpha, write u = x - a and u0 = P - a.

  * u0 != 0 (P != a): L = u0^alpha. On |u - u0| <= |u0|/2, u keeps the sign of
    u0 and |u| lies in [|u0|/2, 3|u0|/2], so by the mean value theorem
        |f(x) - L| <= M |x - P|,   M = |alpha| * max(|u|^(alpha-1)) on that range.
    Hence  delta = min(|u0|/2, eps/M)  works.
  * u0 = 0 (P = a), alpha > 0: L = 0 and |f(x)| = |x - a|^alpha < eps  iff
    |x - a| < eps^(1/alpha), so  delta = eps^(1/alpha).
  * u0 = 0, alpha < 0: |f(x)| -> infinity, so no finite limit exists.
  * alpha = 0: f = 1 (away from x = a), L = 1, any delta works.

Domain: integer alpha allows any real x (x != a if alpha < 0); non-integer alpha
needs x - a >= 0 (> 0 if alpha < 0), so at P = a the limit is one-sided (x -> a+).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

from polynomial import Polynomial


class NoLimit(ValueError):
    """Raised when the limit does not exist (or is infinite)."""


def _is_int(alpha: float) -> bool:
    return float(alpha).is_integer()


def power_function(a: float, alpha: float) -> Callable[[float], float]:
    """f(x) = (x - a)^alpha as a real function (ValueError outside its domain)."""
    def f(x: float) -> float:
        u = x - a
        if u == 0 and alpha < 0:
            raise ValueError("x = a is outside the domain for alpha < 0")
        if u < 0 and not _is_int(alpha):
            raise ValueError("x < a is outside the domain for non-integer alpha")
        if _is_int(alpha):
            return float(u) ** int(alpha)
        return float(u) ** alpha
    return f


def in_power_domain(a: float, alpha: float, x: float) -> bool:
    u = x - a
    if u == 0:
        return alpha >= 0
    return u > 0 or _is_int(alpha)


@dataclass(frozen=True)
class PowerLimit:
    a: float
    alpha: float
    P: float
    L: float
    side: str            # "two-sided" or "right" (x -> P+)

    def delta(self, eps: float) -> float:
        """A delta that provably works for this eps."""
        if eps <= 0:
            raise ValueError("eps must be positive")
        a, alpha, P = self.a, self.alpha, self.P
        u0 = P - a
        if alpha == 0:
            return 1.0
        if u0 == 0:                               # alpha > 0 here
            return eps ** (1 / alpha)
        r = abs(u0) / 2
        M = abs(alpha) * max(r ** (alpha - 1), (3 * r) ** (alpha - 1))
        return min(r, eps / M)

    def explain(self, eps: float) -> str:
        d = self.delta(eps)
        a, alpha, P, L = self.a, self.alpha, self.P, self.L
        head = (f"lim_(x->{P}{'+' if self.side == 'right' else ''}) (x - {a})^{alpha} = {L}\n"
                f"Given eps = {eps}, choose delta = {d:.6g}.\n")
        u0 = P - a
        if alpha == 0:
            body = "f(x) = 1 = L near P, so |f(x) - L| = 0 < eps for any delta."
        elif u0 == 0:
            body = (f"For 0 < |x - {a}| < delta: |f(x) - 0| = |x - {a}|^{alpha} "
                    f"< delta^{alpha} = eps.")
        else:
            r = abs(u0) / 2
            M = abs(alpha) * max(r ** (alpha - 1), (3 * r) ** (alpha - 1))
            body = (f"delta <= |P - a|/2 = {r:.6g} keeps x - a between {u0 - r * (1 if u0 > 0 else -1):.6g} "
                    f"and {u0 + r * (1 if u0 > 0 else -1):.6g}, where |f'(x)| <= M = {M:.6g}.\n"
                    f"By the mean value theorem, for 0 < |x - P| < delta:\n"
                    f"  |f(x) - L| <= M |x - P| < M * delta <= eps.")
        return head + body


def power_limit(a: float, alpha: float, P: float) -> PowerLimit:
    """lim_{x->P} (x - a)^alpha, with the side it is taken from."""
    u0 = P - a
    if u0 < 0 and not _is_int(alpha):
        raise NoLimit(f"(x - a)^{alpha} is undefined near x = {P} < a = {a}")
    if u0 == 0:
        if alpha < 0:
            raise NoLimit(f"|x - a|^{alpha} -> infinity as x -> a: no finite limit")
        side = "two-sided" if _is_int(alpha) else "right"
        return PowerLimit(a, alpha, P, 1.0 if alpha == 0 else 0.0, side)
    return PowerLimit(a, alpha, P, power_function(a, alpha)(P), "two-sided")


# ---- polynomials --------------------------------------------------------------
def polynomial_delta(p: Polynomial, P: float, eps: float) -> float:
    """delta for lim_{x->P} p(x) = p(P).

    For |x - P| <= 1, |x| <= |P| + 1, so |p'(x)| <= M = sum |c_k| (|P| + 1)^k over
    the coefficients c_k of p'. Then |p(x) - p(P)| <= M |x - P|, and
    delta = min(1, eps / M) works.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    R = abs(P) + 1
    M = sum(abs(c) * R**k for k, c in enumerate(p.derivative().coeffs))
    return 1.0 if M == 0 else min(1.0, eps / M)


# ---- numerical checking -------------------------------------------------------
def _samples(P: float, delta: float, side: str, n: int):
    for i in range(1, n + 1):
        for r in (i / (n + 1), 10.0 ** (-12 * i / n)):   # uniform + geometric toward P
            h = delta * r
            yield P + h
            if side == "two-sided":
                yield P - h


def check_epsilon_delta(f: Callable, P: float, L: float, eps: float, delta: float,
                        side: str = "two-sided", domain: Optional[Callable] = None,
                        n: int = 1000) -> tuple[bool, Optional[float]]:
    """Sample x with 0 < |x - P| < delta and test |f(x) - L| < eps.

    Returns (True, None) if every sample passes, else (False, x) with a
    counterexample. Sampling can refute but not prove the claim.
    """
    for x in _samples(P, delta, side, n):
        if x == P or (domain and not domain(x)):
            continue
        if not abs(f(x) - L) < eps:
            return False, x
    return True, None


def refute_limit(f: Callable, P: float, L_claimed: float, L_true: float,
                 side: str = "two-sided", domain: Optional[Callable] = None) -> tuple[float, list]:
    """Show L_claimed is NOT the limit: with eps = |L_true - L_claimed| / 2, every delta
    in 1, 0.1, ..., 1e-8 has some x with 0 < |x - P| < delta and |f(x) - L_claimed| >= eps.
    Returns (eps, [(delta, x), ...])."""
    eps = abs(L_true - L_claimed) / 2
    if eps == 0:
        raise ValueError("claimed limit equals the true limit")
    witnesses = []
    for k in range(9):
        delta = 10.0 ** -k
        ok, x = check_epsilon_delta(f, P, L_claimed, eps, delta, side, domain, n=50)
        if ok:
            raise AssertionError(f"no counterexample found for delta={delta}")
        witnesses.append((delta, x))
    return eps, witnesses


if __name__ == "__main__":
    cases = [(1, 2, 3), (0, 0.5, 0), (2, 1 / 3, 10), (0, -1, 2), (0, 3, -2)]
    for a, alpha, P in cases:
        lim = power_limit(a, alpha, P)
        print(lim.explain(0.01))
        f = power_function(a, alpha)
        for eps in (1, 1e-3, 1e-6):
            ok, _ = check_epsilon_delta(f, P, lim.L, eps, lim.delta(eps), lim.side,
                                        lambda x: in_power_domain(a, alpha, x))
            print(f"  eps={eps:g}: delta={lim.delta(eps):.3g}  sampled check {'passes' if ok else 'FAILS'}")
        print()

    try:
        power_limit(0, -2, 0)
    except NoLimit as e:
        print("(x)^-2 at x -> 0:", e)

    f = power_function(1, 2)
    eps, w = refute_limit(f, 3, 5, 4)
    print(f"\nlim_(x->3) (x-1)^2 != 5: with eps = {eps}, e.g. delta={w[-1][0]:g} has x={w[-1][1]!r}")
