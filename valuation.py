"""The field K(x) of rational functions with the degree valuation.

Degree extends from K[x] to the field K(x) by  deg(p/q) = deg p - deg q,
deg(0) = -inf, and satisfies

    deg(f g)  = deg f + deg g
    deg(f + g) <= max(deg f, deg g)        (equality if deg f != deg g)

so deg is the *negative* of a (non-archimedean) valuation. The valuation is

    v(f) = -deg f            (the place at infinity; v(0) = +inf)
    v(f g)  = v(f) + v(g)
    v(f + g) >= min(v(f), v(g))

and the matching absolute value is  |f| = c^deg(f)  (any c > 1, |0| = 0), which is
ultrametric:  |f + g| <= max(|f|, |g|).

Related structure:
    valuation ring   O = {f : deg f <= 0}   (functions bounded as x -> infinity)
    maximal ideal    m = {f : deg f <  0}   (functions -> 0 as x -> infinity)
    uniformizer      1/x                    (v(1/x) = 1)
    residue field    O/m = K, via f -> lim_{x->inf} f(x)
    completion       K((1/x)): Laurent series  sum_{k <= deg f} c_k x^k

For comparison, ord_a(f) (multiplicity of the root x = a) is the valuation at the
finite place x = a.
"""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Number

from polynomial import Polynomial


def _exact(p: Polynomial) -> Polynomial:
    return Polynomial(c if isinstance(c, Fraction) else Fraction(c) for c in p.coeffs)


class RationalFunction:
    """p(x)/q(x) over Q in lowest terms, with q monic."""

    __slots__ = ("num", "den")

    def __init__(self, num, den=1):
        num = _exact(num if isinstance(num, Polynomial) else Polynomial([num]))
        den = _exact(den if isinstance(den, Polynomial) else Polynomial([den]))
        if den.is_zero():
            raise ZeroDivisionError("zero denominator")
        if num.is_zero():
            num, den = Polynomial([Fraction(0)]), Polynomial([Fraction(1)])
        else:
            g = Polynomial.gcd(num, den)
            num, den = num // g, den // g
            lc = den.leading_coefficient
            num, den = num / lc, den / lc
        self.num, self.den = num, den

    @classmethod
    def x(cls) -> "RationalFunction":
        return cls(Polynomial.x())

    @staticmethod
    def _coerce(o):
        if isinstance(o, RationalFunction):
            return o
        if isinstance(o, (Polynomial, Number)):
            return RationalFunction(o)
        return None

    # ---- field operations -------------------------------------------------
    def __add__(self, o):
        o = self._coerce(o)
        if o is None:
            return NotImplemented
        return RationalFunction(self.num * o.den + o.num * self.den, self.den * o.den)

    __radd__ = __add__

    def __neg__(self):
        return RationalFunction(-self.num, self.den)

    def __sub__(self, o):
        o = self._coerce(o)
        return NotImplemented if o is None else self + (-o)

    def __rsub__(self, o):
        o = self._coerce(o)
        return NotImplemented if o is None else o + (-self)

    def __mul__(self, o):
        o = self._coerce(o)
        if o is None:
            return NotImplemented
        return RationalFunction(self.num * o.num, self.den * o.den)

    __rmul__ = __mul__

    def inverse(self) -> "RationalFunction":
        if self.is_zero():
            raise ZeroDivisionError("0 has no inverse")
        return RationalFunction(self.den, self.num)

    def __truediv__(self, o):
        o = self._coerce(o)
        return NotImplemented if o is None else self * o.inverse()

    def __rtruediv__(self, o):
        o = self._coerce(o)
        return NotImplemented if o is None else o * self.inverse()

    def __pow__(self, n: int):
        if n < 0:
            return self.inverse() ** (-n)
        r = RationalFunction(1)
        for _ in range(n):
            r = r * self
        return r

    def is_zero(self) -> bool:
        return self.num.is_zero()

    def __eq__(self, o):
        o = self._coerce(o)
        if o is None:
            return NotImplemented
        return self.num == o.num and self.den == o.den

    def __hash__(self):
        return hash((self.num, self.den))

    def __call__(self, t):
        return self.num(t) / self.den(t)

    def __repr__(self):
        if self.den == 1:
            return f"{self.num}"
        return f"({self.num}) / ({self.den})"

    # ---- degree, valuation, absolute value --------------------------------
    @property
    def leading_coefficient(self) -> Fraction:
        return self.num.leading_coefficient / self.den.leading_coefficient

    def degree(self) -> float:
        """deg p - deg q; -inf for 0."""
        return -math.inf if self.is_zero() else self.num.degree - self.den.degree

    def valuation(self) -> float:
        """v_inf(f) = -deg f; +inf for 0."""
        return -self.degree()

    def abs_value(self, c: float = 2.0) -> float:
        """|f| = c^deg f (c > 1); 0 for the zero function."""
        if c <= 1:
            raise ValueError("need c > 1")
        return 0.0 if self.is_zero() else c ** self.degree()

    # ---- valuation ring and residue field --------------------------------
    def in_valuation_ring(self) -> bool:
        return self.degree() <= 0

    def in_maximal_ideal(self) -> bool:
        return self.degree() < 0

    def residue(self) -> Fraction:
        """Image in O/m = K: lim_{x->inf} f(x). Only defined for deg f <= 0."""
        if not self.in_valuation_ring():
            raise ValueError("residue only defined on the valuation ring (deg <= 0)")
        return self.leading_coefficient if self.degree() == 0 else Fraction(0)

    def laurent_at_infinity(self, n_terms: int = 6) -> list[tuple[int, Fraction]]:
        """First nonzero terms (k, c_k) of f = sum_{k <= deg f} c_k x^k (the completion K((1/x)))."""
        x = RationalFunction.x()
        out, rest = [], self
        while not rest.is_zero() and len(out) < n_terms:
            k, c = int(rest.degree()), rest.leading_coefficient
            out.append((k, c))
            rest = rest - c * x**k
        return out

    # ---- finite places ----------------------------------------------------
    def ord_at(self, a) -> float:
        """Valuation at x = a: (multiplicity of a as root of num) - (as root of den)."""
        if self.is_zero():
            return math.inf
        lin = Polynomial([-Fraction(a), 1])

        def mult(p):
            m = 0
            while True:
                q, r = divmod(p, lin)
                if not r.is_zero():
                    return m
                p, m = q, m + 1

        return mult(self.num) - mult(self.den)


def check_valuation_axioms(f: RationalFunction, g: RationalFunction) -> dict[str, bool]:
    """Check the valuation / ultrametric axioms on one pair f, g."""
    vf, vg = f.valuation(), g.valuation()
    s = f + g
    return {
        "v(fg) = v(f) + v(g)": (f * g).valuation() == vf + vg,
        "v(f+g) >= min(v(f), v(g))": s.valuation() >= min(vf, vg),
        "equality when v(f) != v(g)": vf == vg or s.valuation() == min(vf, vg),
        "deg(f+g) <= max(deg f, deg g)": s.degree() <= max(f.degree(), g.degree()),
        "|f+g| <= max(|f|, |g|)": s.abs_value() <= max(f.abs_value(), g.abs_value()),
        "|fg| = |f||g|": math.isclose((f * g).abs_value(), f.abs_value() * g.abs_value()),
    }


if __name__ == "__main__":
    X = RationalFunction.x()
    f = (X**3 + 2 * X) / (X - 1)
    g = 3 / (X**2 + 1)
    for name, h in [("f", f), ("g", g), ("f+g", f + g), ("f*g", f * g)]:
        print(f"{name:4} = {h!s:40}  deg = {h.degree():>3}  v = {h.valuation():>3}  |.| = {h.abs_value()}")
    print()
    print("Cancellation: (x^2 + 1) + (-x^2) has deg", (X**2 + 1 - X**2).degree(),
          "< max(2, 2): strict inequality is possible")
    print("g in valuation ring:", g.in_valuation_ring(), "| in maximal ideal:", g.in_maximal_ideal(),
          "| residue:", g.residue())
    h = (2 * X**2 + 1) / (X**2 - X)
    print("h =", h, " residue (limit at infinity) =", h.residue())
    print("Laurent expansion of h in 1/x:",
          " + ".join(f"({c})x^{k}" for k, c in h.laurent_at_infinity(5)))
    print("ord_0(h) =", h.ord_at(0), " ord_1(h) =", h.ord_at(1), " ord_5(h) =", h.ord_at(5))
    print()
    for k, ok in check_valuation_axioms(f, g).items():
        print(f"  {k:32} {ok}")
