"""The ring R[X] of formal polynomials over an arbitrary ring R.

An element of R[X] is a formal expression

    sum_{j=0}^{n} a_j X^j,      n a natural number, a_j in R,

i.e. a finite sequence (a_0, ..., a_n) of elements of R; two polynomials are equal
iff all their coefficients are equal. X is an indeterminate that commutes with
every element of R, so

    (a X^i)(b X^j) = (a b) X^(i+j)        (the order of a, b is kept: R may be
                                          non-commutative)

    (sum a_i X^i) + (sum b_i X^i) = sum (a_i + b_i) X^i
    (sum a_i X^i) (sum b_j X^j)   = sum_k ( sum_{i+j=k} a_i b_j ) X^k

Only the ring operations of R are used, so R can be Z, Q, Z/nZ, a matrix ring,
or R[X] itself (giving R[X][Y]). Facts that differ from polynomials over a field:

  * deg(pq) <= deg p + deg q, with equality for all p, q iff R has no zero divisors
    (over Z/6: (2X)(3X) = 0).
  * A non-constant polynomial can be a unit (over Z/4: (2X + 1)^2 = 1).
  * Division with remainder only works by g whose leading coefficient is a unit.
  * A polynomial is not the same as the function r -> p(r)
    (over Z/2, X^2 + X != 0 but is 0 at every element).
  * Evaluation at r is a ring homomorphism R[X] -> R only when r commutes with R.
"""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import product
from typing import Iterable, Optional


# =============================================================================
# Coefficient rings
# =============================================================================
class Ring:
    """Abstract ring: subclasses define zero, one, add, neg, mul, coerce."""

    is_commutative = True
    is_domain = False          # no zero divisors (and commutative, 1 != 0)
    is_field = False

    # -- required ------------------------------------------------------------
    zero = None
    one = None

    def add(self, a, b): raise NotImplementedError
    def neg(self, a): raise NotImplementedError
    def mul(self, a, b): raise NotImplementedError
    def coerce(self, x): raise NotImplementedError

    # -- derived -------------------------------------------------------------
    def eq(self, a, b) -> bool:
        return a == b

    def is_zero(self, a) -> bool:
        return self.eq(a, self.zero)

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def times(self, n: int, a):
        """n * a = a + a + ... + a (n times), for any integer n."""
        if n < 0:
            return self.times(-n, self.neg(a))
        result, base = self.zero, a
        while n:
            if n & 1:
                result = self.add(result, base)
            base = self.add(base, base)
            n >>= 1
        return result

    def from_int(self, n: int):
        return self.times(n, self.one)

    def power(self, a, n: int):
        if n < 0:
            return self.power(self.inverse(a), -n)
        result, base = self.one, a
        while n:
            if n & 1:
                result = self.mul(result, base)
            base = self.mul(base, base)
            n >>= 1
        return result

    def inverse(self, a):
        raise ValueError(f"{self.fmt(a)} is not a unit in {self}")

    def is_unit(self, a) -> bool:
        try:
            self.inverse(a)
            return True
        except ValueError:
            return False

    def is_nilpotent(self, a) -> bool:
        if self.is_domain:
            return self.is_zero(a)
        els = self.elements()
        if els is None:
            raise NotImplementedError(f"nilpotency test not available in {self}")
        p = a
        for _ in range(len(els) + 1):
            if self.is_zero(p):
                return True
            p = self.mul(p, a)
        return False

    def elements(self) -> Optional[list]:
        """All elements for a finite ring, else None."""
        return None

    # -- gcd / unique factorization structure ----------------------------------
    # Implemented for fields here, for Z in Integers, and for D[X] (D a UFD) in
    # PolynomialRing -- the inductive step of "D a UFD => D[X] a UFD".
    def unit_part(self, a):
        """The unit u with a = u * normalize(a)."""
        if self.is_field:
            return self.one if self.is_zero(a) else a
        raise NotImplementedError(f"no unit normal form in {self}")

    def exact_div(self, a, b):
        """a / b when b divides a (ValueError otherwise)."""
        if self.is_field:
            if self.is_zero(b):
                raise ZeroDivisionError("division by zero")
            return self.mul(a, self.inverse(b))
        raise NotImplementedError(f"exact division not available in {self}")

    def normalize(self, a):
        """Canonical associate of a (e.g. |a| in Z, monic polynomials over a field)."""
        return self.exact_div(a, self.unit_part(a))

    def gcd(self, a, b):
        """Normalized greatest common divisor."""
        if self.is_field:
            return self.zero if self.is_zero(a) and self.is_zero(b) else self.one
        raise NotImplementedError(f"gcd not available in {self}")

    def divides(self, a, b) -> bool:
        """a | b."""
        if self.is_zero(a):
            return self.is_zero(b)
        try:
            self.exact_div(b, a)
            return True
        except ValueError:
            return False

    def fmt(self, a) -> str:
        return str(a)

    # -- ring identity ---------------------------------------------------------
    def _key(self):
        return (type(self).__name__,)

    def __eq__(self, other):
        return isinstance(other, Ring) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())


class Integers(Ring):
    is_domain = True
    zero, one = 0, 1

    def add(self, a, b): return a + b
    def neg(self, a): return -a
    def mul(self, a, b): return a * b
    def coerce(self, x): return int(x)
    def times(self, n, a): return n * a

    def inverse(self, a):
        if a in (1, -1):
            return a
        raise ValueError(f"{a} is not a unit in Z")

    def unit_part(self, a): return -1 if a < 0 else 1
    def gcd(self, a, b): return math.gcd(a, b)

    def exact_div(self, a, b):
        if b == 0:
            raise ZeroDivisionError("division by zero")
        if a % b:
            raise ValueError(f"{b} does not divide {a} in Z")
        return a // b

    def __repr__(self): return "Z"


class Rationals(Ring):
    is_domain = True
    is_field = True
    zero, one = Fraction(0), Fraction(1)

    def add(self, a, b): return a + b
    def neg(self, a): return -a
    def mul(self, a, b): return a * b
    def coerce(self, x): return Fraction(x)
    def times(self, n, a): return n * a

    def inverse(self, a):
        if a == 0:
            raise ValueError("0 is not a unit in Q")
        return 1 / a

    def __repr__(self): return "Q"


class IntegersMod(Ring):
    def __init__(self, n: int):
        if n < 1:
            raise ValueError("modulus must be >= 1")
        self.n = n
        self.zero, self.one = 0, 1 % n
        self.is_domain = n > 1 and all(n % d for d in range(2, math.isqrt(n) + 1))
        self.is_field = self.is_domain             # a finite domain is a field

    def add(self, a, b): return (a + b) % self.n
    def neg(self, a): return (-a) % self.n
    def mul(self, a, b): return (a * b) % self.n
    def coerce(self, x): return int(x) % self.n
    def times(self, n, a): return (n * a) % self.n

    def inverse(self, a):
        try:
            return pow(a, -1, self.n)
        except ValueError:
            raise ValueError(f"{a} is not a unit in Z/{self.n}") from None

    def elements(self): return list(range(self.n))
    def _key(self): return ("Zmod", self.n)
    def __repr__(self): return f"Z/{self.n}"


class MatrixRing(Ring):
    """k x k matrices over R (non-commutative for k >= 2). Elements are tuples of rows."""

    def __init__(self, base: Ring, k: int):
        self.base, self.k = base, k
        z, o = base.zero, base.one
        self.zero = tuple(tuple(z for _ in range(k)) for _ in range(k))
        self.one = tuple(tuple(o if i == j else z for j in range(k)) for i in range(k))
        self.is_commutative = k == 1 and base.is_commutative
        self.is_domain = k == 1 and base.is_domain

    def add(self, a, b):
        return tuple(tuple(self.base.add(x, y) for x, y in zip(r, s)) for r, s in zip(a, b))

    def neg(self, a):
        return tuple(tuple(self.base.neg(x) for x in r) for r in a)

    def mul(self, a, b):
        B = self.base
        out = []
        for i in range(self.k):
            row = []
            for j in range(self.k):
                s = B.zero
                for t in range(self.k):
                    s = B.add(s, B.mul(a[i][t], b[t][j]))
                row.append(s)
            out.append(tuple(row))
        return tuple(out)

    def coerce(self, x):
        if isinstance(x, tuple):
            return tuple(tuple(self.base.coerce(v) for v in r) for r in x)
        c = self.base.coerce(x)
        return tuple(tuple(c if i == j else self.base.zero for j in range(self.k))
                     for i in range(self.k))

    def elements(self):
        be = self.base.elements()
        if be is None:
            return None
        return [tuple(tuple(v[i * self.k:(i + 1) * self.k]) for i in range(self.k))
                for v in product(be, repeat=self.k * self.k)]

    def fmt(self, a):
        return "[" + ", ".join("[" + ", ".join(self.base.fmt(x) for x in r) + "]" for r in a) + "]"

    def _key(self): return ("Mat", self.base._key(), self.k)
    def __repr__(self): return f"M{self.k}({self.base!r})"


# =============================================================================
# The polynomial ring R[X]
# =============================================================================
class PolynomialRing(Ring):
    """R[X]. Itself a Ring, so PolynomialRing(PolynomialRing(Z, 'X'), 'Y') is Z[X][Y]."""

    def __init__(self, base: Ring, var: str = "X"):
        self.base, self.var = base, var
        inner = isinstance(base, PolynomialRing)
        self.vars = (base.vars if inner else ()) + (var,)        # (X1, ..., Xn)
        self.coeff_ring = base.coeff_ring if inner else base      # R in R[X1, ..., Xn]
        if var in self.vars[:-1]:
            raise ValueError(f"indeterminate {var} already used: they must be distinct")
        self.is_commutative = base.is_commutative
        self.is_domain = base.is_domain
        self.zero = Poly(self, ())
        self.one = Poly(self, (base.one,))

    def __call__(self, coeffs: Iterable = ()) -> "Poly":
        """R[X] element from coefficients a_0, a_1, ..., a_n (lowest degree first)."""
        return Poly(self, tuple(self.base.coerce(c) for c in coeffs))

    @property
    def X(self) -> "Poly":
        return Poly(self, (self.base.zero, self.base.one))

    def monomial(self, a, j: int) -> "Poly":
        """a X^j."""
        return Poly(self, (self.base.zero,) * j + (self.base.coerce(a),))

    # -- Ring interface --------------------------------------------------------
    def coerce(self, x) -> "Poly":
        """Elements of this ring, or of any ring it is built on (as constants)."""
        if isinstance(x, Poly) and x.ring == self:
            return x
        return Poly(self, (self.base.coerce(x),))   # recurses down R[X1..Xn-1] -> ... -> R

    def add(self, a, b): return a + b
    def neg(self, a): return -a
    def mul(self, a, b): return a * b
    def fmt(self, a): return str(a)

    def inverse(self, p: "Poly") -> "Poly":
        """Inverse of a unit of R[X] (R commutative): p = u + N, u a unit of R,
        N nilpotent, and p^-1 = u^-1 * sum_k (-u^-1 N)^k (a finite sum)."""
        p = self.coerce(p)
        if not self.is_commutative:
            raise NotImplementedError("unit inverse implemented for commutative R only")
        if not p.is_unit():
            raise ValueError(f"{p} is not a unit in {self}")
        u_inv = self.base.inverse(p[0])
        N = self.one - p * u_inv                 # nilpotent, constant term 0
        total, term = self.one, self.one
        while True:
            term = term * N
            if term.is_zero():
                break
            total = total + term
        return total * u_inv

    def is_nilpotent(self, p: "Poly") -> bool:
        p = self.coerce(p)
        if not self.is_commutative:
            raise NotImplementedError
        return all(self.base.is_nilpotent(a) for a in p.coeffs)

    def elements(self):
        return None                              # R[X] is infinite unless R = 0

    def _key(self): return ("Poly", self.base._key(), self.var)

    def __repr__(self): return f"{self.coeff_ring!r}[{', '.join(self.vars)}]"

    # -- D[X] is a UFD when D is (Gauss) -------------------------------------
    def _const(self, a) -> "Poly":
        return Poly(self, (a,))

    def unit_part(self, p: "Poly") -> "Poly":
        p = self.coerce(p)
        return self.one if p.is_zero() else self._const(self.base.unit_part(p.leading_coefficient))

    def exact_div(self, f: "Poly", g: "Poly") -> "Poly":
        f, g = self.coerce(f), self.coerce(g)
        if g.is_zero():
            raise ZeroDivisionError("division by the zero polynomial")
        B = self.base
        q, r = self.zero, f
        while not r.is_zero():
            if r.degree < g.degree:
                raise ValueError(f"{g} does not divide {f}")
            c = B.exact_div(r.leading_coefficient, g.leading_coefficient)   # may raise
            t = self.monomial(c, r.degree - g.degree)
            q, r = q + t, r - t * g
        return q

    def content(self, p: "Poly"):
        """gcd of the coefficients of p, an element of D."""
        g = self.base.zero
        for c in self.coerce(p).coeffs:
            g = self.base.gcd(g, c)
        return g

    def primitive_part(self, p: "Poly") -> "Poly":
        p = self.coerce(p)
        if p.is_zero():
            return p
        c = self.content(p)
        return Poly(self, tuple(self.base.exact_div(a, c) for a in p.coeffs))

    def pseudo_remainder(self, f: "Poly", g: "Poly") -> "Poly":
        """r with lc(g)^k f = q g + r, deg r < deg g: division without dividing in D."""
        f, g = self.coerce(f), self.coerce(g)
        lc = self._const(g.leading_coefficient)
        r = f
        while not r.is_zero() and r.degree >= g.degree:
            r = r * lc - self.monomial(r.leading_coefficient, r.degree - g.degree) * g
        return r

    def gcd(self, f: "Poly", g: "Poly") -> "Poly":
        """Normalized gcd in D[X] via contents and the primitive remainder sequence:
        gcd(f, g) = gcd(cont f, cont g) * gcd(pp f, pp g)   (Gauss's lemma)."""
        f, g = self.coerce(f), self.coerce(g)
        if f.is_zero():
            return self.normalize(g)
        if g.is_zero():
            return self.normalize(f)
        c = self.base.gcd(self.content(f), self.content(g))
        a, b = self.primitive_part(f), self.primitive_part(g)
        if a.degree < b.degree:
            a, b = b, a
        while not b.is_zero():
            r = self.pseudo_remainder(a, b)
            a, b = b, self.primitive_part(r)
        return self.normalize(self.primitive_part(a) * self._const(c))

    def lcm(self, f: "Poly", g: "Poly") -> "Poly":
        f, g = self.coerce(f), self.coerce(g)
        if f.is_zero() or g.is_zero():
            return self.zero
        return self.normalize(self.exact_div(f * g, self.gcd(f, g)))


class Poly:
    """An element sum a_j X^j of a PolynomialRing; coefficients stored lowest first."""

    __slots__ = ("ring", "coeffs")

    def __init__(self, ring: PolynomialRing, coeffs: tuple):
        R = ring.base
        c = list(coeffs)
        while c and R.is_zero(c[-1]):
            c.pop()
        self.ring, self.coeffs = ring, tuple(c)

    # -- structure -------------------------------------------------------------
    @property
    def degree(self) -> float:
        """n for a_n != 0 the last coefficient; -inf for the zero polynomial."""
        return len(self.coeffs) - 1 if self.coeffs else -math.inf

    @property
    def leading_coefficient(self):
        return self.coeffs[-1] if self.coeffs else self.ring.base.zero

    def __getitem__(self, j: int):
        return self.coeffs[j] if 0 <= j < len(self.coeffs) else self.ring.base.zero

    def is_zero(self) -> bool:
        return not self.coeffs

    def is_monic(self) -> bool:
        return bool(self.coeffs) and self.ring.base.eq(self.coeffs[-1], self.ring.base.one)

    # -- ring operations -------------------------------------------------------
    def _c(self, other) -> Optional["Poly"]:
        try:
            return self.ring.coerce(other)
        except (TypeError, ValueError):
            return None

    def _padded(self, o: "Poly") -> tuple[int, list, list]:
        """Write both as sum_{j=0}^{n} with a common n (missing a_j, b_j are 0)."""
        n = max(len(self.coeffs), len(o.coeffs), 1) - 1
        a = [self[j] for j in range(n + 1)]
        b = [o[j] for j in range(n + 1)]
        return n, a, b

    def __add__(self, other):
        """sum_{j=0}^{n} (a_j + b_j) X^j."""
        o = self._c(other)
        if o is None:
            return NotImplemented
        R = self.ring.base
        n, a, b = self._padded(o)
        return Poly(self.ring, tuple(R.add(a[j], b[j]) for j in range(n + 1)))

    def __radd__(self, other):
        o = self._c(other)
        return NotImplemented if o is None else o + self

    def __neg__(self):
        R = self.ring.base
        return Poly(self.ring, tuple(R.neg(a) for a in self.coeffs))

    def __sub__(self, other):
        o = self._c(other)
        return NotImplemented if o is None else self + (-o)

    def __rsub__(self, other):
        o = self._c(other)
        return NotImplemented if o is None else o + (-self)

    def __mul__(self, other):
        """sum_{j=0}^{2n} ( sum_{i=0}^{j} a_i b_(j-i) ) X^j,  with a_i = b_i = 0 for i > n."""
        o = self._c(other)
        if o is None:
            return NotImplemented
        R = self.ring.base
        n, a, b = self._padded(o)
        coef = lambda k, seq: seq[k] if k <= n else R.zero
        c = []
        for j in range(2 * n + 1):
            s = R.zero
            for i in range(j + 1):
                s = R.add(s, R.mul(coef(i, a), coef(j - i, b)))   # a_i before b_(j-i)
            c.append(s)
        return Poly(self.ring, tuple(c))

    def explain_product(self, other) -> str:
        """Show c_j = sum_{i=0}^{j} a_i b_(j-i) for j = 0..2n."""
        o = self.ring.coerce(other)
        R = self.ring.base
        n, a, b = self._padded(o)
        coef = lambda k, seq: seq[k] if k <= n else R.zero
        lines = [f"n = {n}:  a = {[R.fmt(v) for v in a]},  b = {[R.fmt(v) for v in b]}"]
        for j in range(2 * n + 1):
            parts = " + ".join(f"{R.fmt(coef(i, a))}*{R.fmt(coef(j - i, b))}" for i in range(j + 1))
            lines.append(f"  c_{j} = {parts} = {R.fmt((self * o)[j])}")
        lines.append(f"  product = {self * o}")
        return "\n".join(lines)

    def __rmul__(self, other):
        o = self._c(other)
        return NotImplemented if o is None else o * self

    def __pow__(self, n: int):
        return self.ring.power(self, n)

    def __eq__(self, other):
        o = self._c(other)
        if o is None:
            return NotImplemented
        R = self.ring.base
        return len(self.coeffs) == len(o.coeffs) and all(
            R.eq(a, b) for a, b in zip(self.coeffs, o.coeffs))

    def __hash__(self):
        return hash((self.ring, self.coeffs))

    # -- evaluation ------------------------------------------------------------
    def __call__(self, r):
        """Substitute X = r: sum a_j r^j (coefficients on the left).

        r may be an element of R, or of R[X] itself (composition p(q(X))).
        """
        if isinstance(r, Poly) and r.ring == self.ring:
            result = self.ring.zero
            for a in reversed(self.coeffs):
                result = result * r + Poly(self.ring, (a,))
            return result
        R = self.ring.base
        r = R.coerce(r)
        result = R.zero
        for a in reversed(self.coeffs):            # Horner: (..(a_n r + a_{n-1}) r + ..)
            result = R.add(R.mul(result, r), a)
        return result

    def as_function(self) -> tuple:
        """The induced function R -> R as its table of values (finite R only)."""
        els = self.ring.base.elements()
        if els is None:
            raise ValueError(f"{self.ring.base} is infinite")
        return tuple(self(r) for r in els)

    # -- division, derivative, units -------------------------------------------
    def __divmod__(self, g):
        """f = q g + r with deg r < deg g. Needs lc(g) to be a unit of R."""
        g = self._c(g)
        if g is None:
            return NotImplemented
        if g.is_zero():
            raise ZeroDivisionError("division by the zero polynomial")
        R = self.ring.base
        try:
            inv = R.inverse(g.leading_coefficient)
        except ValueError:
            raise ValueError(f"leading coefficient {R.fmt(g.leading_coefficient)} of {g} is not a "
                             f"unit in {R}: no division algorithm") from None
        q, r = self.ring.zero, self
        while not r.is_zero() and r.degree >= g.degree:
            term = self.ring.monomial(R.mul(r.leading_coefficient, inv), r.degree - g.degree)
            q, r = q + term, r - term * g
        return q, r

    def __floordiv__(self, g):
        return divmod(self, g)[0]

    def __mod__(self, g):
        return divmod(self, g)[1]

    def derivative(self) -> "Poly":
        """Formal derivative: sum j a_j X^(j-1) (j a_j = a_j + ... + a_j)."""
        R = self.ring.base
        return Poly(self.ring, tuple(R.times(j, a) for j, a in enumerate(self.coeffs) if j))

    def is_unit(self) -> bool:
        """For commutative R: unit iff a_0 is a unit and a_1, ..., a_n are nilpotent."""
        R = self.ring.base
        if not self.ring.is_commutative:
            raise NotImplementedError("unit test implemented for commutative R only")
        return bool(self.coeffs) and R.is_unit(self.coeffs[0]) and all(
            R.is_nilpotent(a) for a in self.coeffs[1:])

    def inverse(self) -> "Poly":
        return self.ring.inverse(self)

    # -- several variables -------------------------------------------------------
    def terms(self) -> dict:
        """{(e1, ..., en): c} for c X1^e1 ... Xn^en, c in the coefficient ring R."""
        R = self.ring.base
        out = {}
        for j, a in enumerate(self.coeffs):
            if isinstance(R, PolynomialRing):
                for e, c in a.terms().items():
                    out[e + (j,)] = c
            elif not R.is_zero(a):
                out[(j,)] = a
        return out

    # -- display ---------------------------------------------------------------
    def __repr__(self):
        R, x = self.ring.base, self.ring.var
        if not self.coeffs:
            return "0"
        if isinstance(R, PolynomialRing):
            return _fmt_terms(self.terms(), self.ring.vars, self.ring.coeff_ring)
        terms = []
        for j in range(len(self.coeffs) - 1, -1, -1):
            a = self.coeffs[j]
            if R.is_zero(a):
                continue
            s = R.fmt(a)
            if j and R.eq(a, R.one):
                s = ""
            elif j and isinstance(R, PolynomialRing) and len(a.coeffs) > 1 or " " in s:
                s = f"({s})"
            mon = "" if j == 0 else x if j == 1 else f"{x}^{j}"
            terms.append(s + mon if s else mon)
        return " + ".join(terms).replace("+ -", "- ")


def _fmt_terms(terms: dict, names, K: Ring) -> str:
    """c X1^e1 ... Xn^en terms, highest total degree first (graded reverse lex)."""
    order = sorted(terms, key=lambda e: (sum(e), tuple(-v for v in reversed(e))), reverse=True)
    out = []
    for e in order:
        c = terms[e]
        mon = "*".join(n if k == 1 else f"{n}^{k}" for n, k in zip(names, e) if k)
        s = K.fmt(c)
        sign = ""
        if s.startswith("-") and " " not in s:
            sign, s = "-", s[1:]
        if " " in s or ("/" in s and mon):
            s = f"({s})"
        s = sign + s
        if not mon:
            out.append(s)
        elif K.eq(c, K.one):
            out.append(mon)
        elif K.eq(c, K.neg(K.one)):
            out.append("-" + mon)
        else:
            out.append(f"{s}*{mon}")
    return " + ".join(out).replace("+ -", "- ")


if __name__ == "__main__":
    ZX = PolynomialRing(Integers())
    X = ZX.X
    p = 3 * X**2 - 2 * X + 1
    print(f"In {ZX}:  p = {p},  p(2) = {p(2)},  p' = {p.derivative()}")
    print(f"  (X^3 - 1) divided by monic (X - 1): {divmod(X**3 - 1, X - 1)}")
    try:
        divmod(X**2, 2 * X + 1)
    except ValueError as e:
        print("  divide by 2X + 1:", e)

    Z6 = PolynomialRing(IntegersMod(6))
    a, b = Z6([0, 2]), Z6([0, 3])
    print(f"\nIn {Z6}:  ({a})({b}) = {a * b}   deg {a.degree} + deg {b.degree} != deg {(a * b).degree}")

    Z4 = PolynomialRing(IntegersMod(4))
    u = Z4([1, 2])
    print(f"In {Z4}:  ({u})^2 = {u * u}  -> {u} is a unit, inverse {u.inverse()}")

    Z2 = PolynomialRing(IntegersMod(2))
    f = Z2([0, 1, 1])
    print(f"In {Z2}:  f = {f} is nonzero, but its values on Z/2 are {f.as_function()}")

    Z3 = PolynomialRing(IntegersMod(3))
    print(f"In {Z3}:  d/dX X^3 = {(Z3.X ** 3).derivative()}")

    M = MatrixRing(Integers(), 2)
    MX = PolynomialRing(M)
    A, B = ((0, 1), (0, 0)), ((0, 0), (1, 0))
    pA, pB = MX.monomial(A, 1), MX.monomial(B, 0)
    print(f"\nIn {MX} (non-commutative R):  (A X)(B) = {pA * pB},  (B)(A X) = {pB * pA}")
    q = MX.X
    print(f"  X * B = B * X: {q * pB == pB * q}   (X is central)")
    print(f"  p = X, q = B: (pq)(A) = {M.fmt((q * pB)(A))}  but p(A) q(A) = {M.fmt(M.mul(q(A), pB(A)))}")

    ZXY = PolynomialRing(ZX, "Y")
    Y, Xc = ZXY.X, ZXY.coerce(X)
    print(f"\nIn {ZXY}:  (X + Y)^2 = {(Xc + Y) ** 2}")
