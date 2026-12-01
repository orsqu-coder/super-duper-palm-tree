"""Polynomials in several variables, built inductively:

    R[X1, ..., Xn] = (R[X1, ..., Xn-1])[Xn]

with X1, ..., Xn distinct commuting indeterminates. Two classical facts:

Hilbert basis theorem
    If R is a Noetherian ring with identity, so is R[X] -- and by induction so is
    R[X1, ..., Xn]. Equivalently: every ideal is finitely generated, and every
    ascending chain of ideals I1 ⊆ I2 ⊆ ... stabilizes.
    Over a field K this is made effective by Gröbner bases (Buchberger's
    algorithm): a finite basis G of an ideal with which ideal membership is
    decided by division. Here: groebner_basis, in_ideal, chain_stabilization.

Gauss: unique factorization
    If D is a UFD ("Gaussian domain") then so is D[X] (Gauss's lemma: the
    content of a product is the product of the contents). Since a field K is a
    UFD, induction gives that K[X1, ..., Xn] -- and Z[X1, ..., Xn] -- are UFDs.
    The gcd in polyring.PolynomialRing follows exactly this induction: gcd in
    D[Xn] uses gcd in D = R[X1, ..., Xn-1]. Here: gcd, lcm, content, gauss_lemma.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

from polyring import Poly, PolynomialRing, Ring

Monomial = tuple  # exponent vector (e1, ..., en)


# =============================================================================
# Construction
# =============================================================================
def polynomial_ring(R: Ring, names: Sequence[str] | str) -> tuple[PolynomialRing, tuple[Poly, ...]]:
    """R[X1, ..., Xn] built as (R[X1, ..., Xn-1])[Xn]; returns (ring, (X1, ..., Xn))."""
    if isinstance(names, str):
        names = names.replace(",", " ").split()
    if not names:
        raise ValueError("need at least one indeterminate")
    if len(set(names)) != len(names):
        raise ValueError("indeterminates must be distinct")
    ring: Ring = R
    for name in names:
        ring = PolynomialRing(ring, name)
    return ring, tuple(variable(ring, i) for i in range(len(names)))


def variable(ring: PolynomialRing, i: int) -> Poly:
    """X_(i+1) as an element of the top ring R[X1, ..., Xn]."""
    n = len(ring.vars)
    return from_terms(ring, {tuple(1 if k == i else 0 for k in range(n)): ring.coeff_ring.one})


def from_terms(ring: PolynomialRing, terms: dict) -> Poly:
    """Inverse of Poly.terms(): build sum c X^e by recursing through the tower."""
    base = ring.base
    by_last: dict[int, dict] = {}
    for e, c in terms.items():
        by_last.setdefault(e[-1], {})[e[:-1]] = c
    if not by_last:
        return ring.zero
    top = max(by_last)
    if isinstance(base, PolynomialRing):
        coeffs = tuple(from_terms(base, by_last.get(j, {})) for j in range(top + 1))
    else:
        coeffs = tuple(by_last.get(j, {}).get((), base.zero) for j in range(top + 1))
    return Poly(ring, coeffs)


def total_degree(p: Poly) -> float:
    t = p.terms()
    return max(map(sum, t)) if t else float("-inf")


# =============================================================================
# Monomial orders
# =============================================================================
def lex(e: Monomial):
    """X1 > X2 > ... > Xn, compared lexicographically."""
    return e


def grlex(e: Monomial):
    return (sum(e), e)


def grevlex(e: Monomial):
    return (sum(e), tuple(-v for v in reversed(e)))


ORDERS = {"lex": lex, "grlex": grlex, "grevlex": grevlex}


# =============================================================================
# Gröbner bases over a field (effective Hilbert basis theorem)
# =============================================================================
class _Ideal:
    """Sparse dict arithmetic {monomial: coefficient} over a field K."""

    def __init__(self, K: Ring, order: Callable):
        if not K.is_field:
            raise ValueError(f"Gröbner bases here need a field of coefficients, not {K}")
        self.K, self.key = K, order

    def lm(self, f: dict) -> Monomial:
        return max(f, key=self.key)

    def monic(self, f: dict) -> dict:
        inv = self.K.inverse(f[self.lm(f)])
        return {e: self.K.mul(c, inv) for e, c in f.items()}

    def sub_mul(self, f: dict, c, m: Monomial, g: dict) -> dict:
        """f - c X^m g."""
        K, out = self.K, dict(f)
        for e, a in g.items():
            k = tuple(x + y for x, y in zip(e, m))
            v = K.sub(out.get(k, K.zero), K.mul(c, a))
            if K.is_zero(v):
                out.pop(k, None)
            else:
                out[k] = v
        return out

    @staticmethod
    def divides(a: Monomial, b: Monomial) -> bool:
        return all(x <= y for x, y in zip(a, b))

    def reduce(self, f: dict, G: list[dict]) -> dict:
        """Remainder of f on multivariate division by G (fully reduced)."""
        K, r, f = self.K, {}, dict(f)
        lms = [(self.lm(g), g) for g in G]
        while f:
            m = self.lm(f)
            for lg, g in lms:
                if self.divides(lg, m):
                    c = K.mul(f[m], K.inverse(g[lg]))
                    f = self.sub_mul(f, c, tuple(x - y for x, y in zip(m, lg)), g)
                    break
            else:
                r[m] = f.pop(m)
        return r

    def s_poly(self, f: dict, g: dict) -> dict:
        lf, lg = self.lm(f), self.lm(g)
        L = tuple(max(a, b) for a, b in zip(lf, lg))
        K = self.K
        s = self.sub_mul({}, K.neg(K.inverse(f[lf])), tuple(a - b for a, b in zip(L, lf)), f)
        return self.sub_mul(s, K.inverse(g[lg]), tuple(a - b for a, b in zip(L, lg)), g)

    def groebner(self, F: list[dict]) -> list[dict]:
        G = [self.monic(f) for f in F if f]
        pairs = [(i, j) for j in range(len(G)) for i in range(j)]
        while pairs:
            i, j = pairs.pop()
            li, lj = self.lm(G[i]), self.lm(G[j])
            if all(a == 0 or b == 0 for a, b in zip(li, lj)):
                continue                       # Buchberger's criterion: coprime leading terms
            r = self.reduce(self.s_poly(G[i], G[j]), G)
            if r:
                G.append(self.monic(r))
                pairs.extend((k, len(G) - 1) for k in range(len(G) - 1))
        # reduced Gröbner basis: drop redundant leading terms, then inter-reduce
        G = [g for k, g in enumerate(G)
             if not any(self.divides(self.lm(h), self.lm(g)) and (self.lm(h) != self.lm(g) or l < k)
                        for l, h in enumerate(G) if l != k)]
        G = [self.monic(self.reduce(g, [h for h in G if h is not g]) or g) for g in G]
        return sorted(G, key=lambda g: self.key(self.lm(g)), reverse=True)


def _ideal(ring: PolynomialRing, order: str) -> _Ideal:
    return _Ideal(ring.coeff_ring, ORDERS[order])


def groebner_basis(gens: Iterable[Poly], order: str = "grevlex") -> list[Poly]:
    """Reduced Gröbner basis of the ideal (gens) in K[X1, ..., Xn]: a finite basis."""
    gens = list(gens)
    ring = gens[0].ring
    I = _ideal(ring, order)
    return [from_terms(ring, g) for g in I.groebner([f.terms() for f in gens])]


def reduce(f: Poly, G: Sequence[Poly], order: str = "grevlex") -> Poly:
    """Remainder of f modulo a Gröbner basis G (the normal form of f)."""
    I = _ideal(f.ring, order)
    return from_terms(f.ring, I.reduce(f.terms(), [g.terms() for g in G]))


def in_ideal(f: Poly, gens: Sequence[Poly], order: str = "grevlex") -> bool:
    """f ∈ (gens)  iff  f reduces to 0 modulo a Gröbner basis of (gens)."""
    return reduce(f, groebner_basis(gens, order), order).is_zero()


def same_ideal(F: Sequence[Poly], G: Sequence[Poly], order: str = "grevlex") -> bool:
    """Two ideals are equal iff their reduced Gröbner bases are equal."""
    return groebner_basis(F, order) == groebner_basis(G, order)


def chain_stabilization(fs: Sequence[Poly], order: str = "grevlex") -> list[bool]:
    """For I_k = (f_1, ..., f_k): entry k-1 says whether I_(k-1) ⊊ I_k (a strict step).

    The Hilbert basis theorem says every chain I_1 ⊆ I_2 ⊆ ... has only finitely
    many strict steps."""
    steps, G = [], []
    for f in fs:
        strict = not G or not reduce(f, G, order).is_zero()
        steps.append(strict)
        if strict:
            G = groebner_basis([*G, f], order)
    return steps


# =============================================================================
# Unique factorization (Gaussian domain)
# =============================================================================
def gcd(f: Poly, g: Poly) -> Poly:
    return f.ring.gcd(f, g)


def lcm(f: Poly, g: Poly) -> Poly:
    return f.ring.lcm(f, g)


def content(p: Poly):
    """Content w.r.t. the last variable Xn: an element of R[X1, ..., Xn-1]."""
    return p.ring.content(p)


def gauss_lemma_holds(f: Poly, g: Poly) -> bool:
    """cont(f g) = cont(f) cont(g) (up to normalization) in D[Xn]."""
    D = f.ring.base
    return D.eq(content(f * g), D.normalize(D.mul(content(f), content(g))))


def coprime(f: Poly, g: Poly) -> bool:
    return gcd(f, g) == f.ring.one


if __name__ == "__main__":
    from polyring import Integers, Rationals

    print("Inductive construction")
    R3, (X, Y, Z) = polynomial_ring(Integers(), "X Y Z")
    print(f"  {R3} = (({R3.base.base})[{R3.base.var}])[{R3.var}]")
    p = (X + Y * Z) ** 2 - 3 * X * Z
    print(f"  p = {p}")
    print(f"  as a polynomial in Z with coefficients in {R3.base}: "
          + ", ".join(f"[Z^{j}]: {c}" for j, c in enumerate(p.coeffs)))

    print("\nGaussian domain: gcd via contents (Gauss's lemma), recursively")
    h = X * Y - Z**2
    f, g = h * (X + 2 * Y), h * (3 * X - Z) * (Y + 1)
    print(f"  f = {f}\n  g = {g}\n  gcd(f, g) = {gcd(f, g)}")
    a, b = 2 * X * Z + 4 * Y * Z, 3 * X**2 * Z**2 + 6 * Z
    print(f"  content_Z({a}) = {content(a)},  content_Z({b}) = {content(b)},  "
          f"content_Z(product) = {content(a * b)}")

    print("\nHilbert basis theorem over Q[X, Y]")
    QXY, (x, y) = polynomial_ring(Rationals(), "X Y")
    gens = [x**k - y**k for k in range(1, 7)]
    print(f"  (X - Y, X^2 - Y^2, ..., X^6 - Y^6) has reduced Gröbner basis {groebner_basis(gens)}")
    chain = [x**5, x**4 * y, x**3 * y**2, x**2 * y**3, x * y**4, y**5,
             x**3 * y**3 + y**7, x**2 * y**4 - 5 * x**6]
    print("  chain (X^5) ⊆ (X^5, X^4Y) ⊆ ... strict steps:", chain_stabilization(chain))
    G = groebner_basis([x**2 + y**2 - 1, x - y], "lex")
    print(f"  circle ∩ line, lex Gröbner basis: {G}")
