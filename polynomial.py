"""A small, dependency-free polynomial class with exact arithmetic support.

Coefficients are stored lowest degree first: Polynomial([1, 2, 3]) is 1 + 2x + 3x^2.
Any numeric type works (int, float, Fraction, complex).
"""

from __future__ import annotations

from fractions import Fraction
from itertools import zip_longest
from numbers import Number
from typing import Iterable, Sequence


class Polynomial:
    __slots__ = ("_coeffs",)

    def __init__(self, coeffs: Iterable[Number] = (0,)):
        c = list(coeffs) or [0]
        while len(c) > 1 and c[-1] == 0:
            c.pop()
        self._coeffs: tuple = tuple(c)

    # ---- construction helpers -------------------------------------------
    @classmethod
    def from_roots(cls, roots: Iterable[Number]) -> "Polynomial":
        """Monic polynomial with the given roots: prod (x - r)."""
        p = cls([1])
        for r in roots:
            p *= cls([-r, 1])
        return p

    @classmethod
    def monomial(cls, degree: int, coeff: Number = 1) -> "Polynomial":
        if degree < 0:
            raise ValueError("degree must be non-negative")
        return cls([0] * degree + [coeff])

    @classmethod
    def x(cls) -> "Polynomial":
        return cls([0, 1])

    # ---- basic properties -----------------------------------------------
    @property
    def coeffs(self) -> tuple:
        return self._coeffs

    @property
    def degree(self) -> int:
        """Degree; the zero polynomial has degree -1 by convention."""
        return -1 if self.is_zero() else len(self._coeffs) - 1

    @property
    def leading_coefficient(self) -> Number:
        return self._coeffs[-1]

    def is_zero(self) -> bool:
        return len(self._coeffs) == 1 and self._coeffs[0] == 0

    def __getitem__(self, i: int) -> Number:
        return self._coeffs[i] if 0 <= i < len(self._coeffs) else 0

    def __len__(self) -> int:
        return len(self._coeffs)

    # ---- evaluation -----------------------------------------------------
    def __call__(self, x):
        """Evaluate with Horner's method. x may be a number or a Polynomial."""
        result = 0
        for c in reversed(self._coeffs):
            result = result * x + c
        return result

    # ---- arithmetic -----------------------------------------------------
    @staticmethod
    def _coerce(other) -> "Polynomial | None":
        if isinstance(other, Polynomial):
            return other
        if isinstance(other, Number):
            return Polynomial([other])
        return None

    def __neg__(self):
        return Polynomial(-c for c in self._coeffs)

    def __pos__(self):
        return self

    def __add__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return Polynomial(a + b for a, b in zip_longest(self._coeffs, o._coeffs, fillvalue=0))

    __radd__ = __add__

    def __sub__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self + (-o)

    def __rsub__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return o - self

    def __mul__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        out = [0] * (len(self._coeffs) + len(o._coeffs) - 1)
        for i, a in enumerate(self._coeffs):
            if a == 0:
                continue
            for j, b in enumerate(o._coeffs):
                out[i + j] += a * b
        return Polynomial(out)

    __rmul__ = __mul__

    def __pow__(self, n: int):
        if not isinstance(n, int) or n < 0:
            raise ValueError("exponent must be a non-negative integer")
        result, base = Polynomial([1]), self
        while n:
            if n & 1:
                result *= base
            base *= base
            n >>= 1
        return result

    def __divmod__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        if o.is_zero():
            raise ZeroDivisionError("polynomial division by zero")
        rem = list(self._coeffs)
        lead = o.leading_coefficient
        dq = len(rem) - len(o._coeffs)
        if dq < 0:
            return Polynomial([0]), Polynomial(rem)
        quot = [0] * (dq + 1)
        for k in range(dq, -1, -1):
            q = _div(rem[k + len(o._coeffs) - 1], lead)
            quot[k] = q
            if q != 0:
                for j, b in enumerate(o._coeffs):
                    rem[k + j] -= q * b
        return Polynomial(quot), Polynomial(rem[: len(o._coeffs) - 1] or [0])

    def __floordiv__(self, other):
        r = self.__divmod__(other)
        return r if r is NotImplemented else r[0]

    def __mod__(self, other):
        r = self.__divmod__(other)
        return r if r is NotImplemented else r[1]

    def __truediv__(self, other):
        """Divide by a scalar only; use // and % (or divmod) for polynomials."""
        if isinstance(other, Number):
            if other == 0:
                raise ZeroDivisionError("division by zero")
            return Polynomial(_div(c, other) for c in self._coeffs)
        return NotImplemented

    # ---- calculus -------------------------------------------------------
    def derivative(self, n: int = 1) -> "Polynomial":
        p = self
        for _ in range(n):
            p = Polynomial(i * c for i, c in enumerate(p._coeffs) if i > 0)
        return p

    def integral(self, constant: Number = 0) -> "Polynomial":
        return Polynomial([constant] + [_div(c, i + 1) for i, c in enumerate(self._coeffs)])

    # ---- algebra --------------------------------------------------------
    def compose(self, other: "Polynomial") -> "Polynomial":
        """Return self(other(x))."""
        return Polynomial._coerce(self(other))

    def monic(self) -> "Polynomial":
        if self.is_zero():
            raise ValueError("zero polynomial has no monic form")
        return self / self.leading_coefficient

    @staticmethod
    def gcd(a: "Polynomial", b: "Polynomial") -> "Polynomial":
        """Monic greatest common divisor (exact with int/Fraction coefficients)."""
        while not b.is_zero():
            a, b = b, a % b
        return a if a.is_zero() else a.monic()

    def roots(self, tol: float = 1e-12, max_iter: int = 500) -> list[complex]:
        """Numerical roots (complex) via the Durand–Kerner method."""
        n = self.degree
        if n < 1:
            return []
        lead = complex(self.leading_coefficient)
        c = [complex(x) / lead for x in self._coeffs]
        p = Polynomial(c)
        z = [complex(0.4, 0.9) ** k for k in range(n)]
        for _ in range(max_iter):
            delta = 0.0
            for i in range(n):
                denom = 1
                for j in range(n):
                    if i != j:
                        denom *= z[i] - z[j]
                step = p(z[i]) / denom if denom != 0 else 0
                z[i] -= step
                delta = max(delta, abs(step))
            if delta < tol:
                break
        return [complex(round(r.real, 12), round(r.imag, 12)) for r in z]

    # ---- comparison / hashing ------------------------------------------
    def __eq__(self, other):
        o = self._coerce(other)
        if o is None:
            return NotImplemented
        return self._coeffs == o._coeffs

    def __hash__(self):
        return hash(self._coeffs)

    def __bool__(self):
        return not self.is_zero()

    # ---- display --------------------------------------------------------
    def __repr__(self):
        return f"Polynomial({list(self._coeffs)!r})"

    def __str__(self):
        if self.is_zero():
            return "0"
        terms = []
        for i in range(len(self._coeffs) - 1, -1, -1):
            c = self._coeffs[i]
            if c == 0:
                continue
            neg = _is_negative(c)
            mag = -c if neg else c
            if i == 0:
                body = _fmt(mag)
            else:
                coef = "" if mag == 1 else _fmt(mag)
                body = coef + ("x" if i == 1 else f"x^{i}")
            if not terms:
                terms.append(("-" if neg else "") + body)
            else:
                terms.append(("- " if neg else "+ ") + body)
        return " ".join(terms)


def _div(a, b):
    """Exact division for integers (via Fraction), true division otherwise."""
    if isinstance(a, int) and isinstance(b, int):
        q = Fraction(a, b)
        return q.numerator if q.denominator == 1 else q
    return a / b


def _is_negative(c) -> bool:
    try:
        return c < 0
    except TypeError:  # complex
        return False


def _fmt(c) -> str:
    if isinstance(c, complex):
        return f"({c})"
    if isinstance(c, Fraction):
        return f"({c})" if c.denominator != 1 else str(c.numerator)
    if isinstance(c, float) and c.is_integer():
        return str(int(c))
    return str(c)


if __name__ == "__main__":
    x = Polynomial.x()
    p = 3 * x**3 - 2 * x + 5
    print("p(x)      =", p)
    print("p(2)      =", p(2))
    print("p'(x)     =", p.derivative())
    print("∫p dx     =", p.integral())
    q = Polynomial.from_roots([1, 2, 3])
    print("q(x)      =", q)
    print("q roots   =", q.roots())
    print("q // (x-1)=", q // (x - 1))
