"""Point groups: symmetry operations, multiplication (Cayley) table, classes and
character table.

A point group is a finite group of 3x3 orthogonal matrices (symmetry operations
fixing a point). Operations are generated from a few generators, named
(E, C_n^k, i, sigma, S_n^k), sorted into conjugacy classes, and the character
table is computed from the class multiplication coefficients (Burnside's
algorithm), not looked up:

    C_r C_s = sum_t c_rst C_t,   omega_r omega_s = sum_t c_rst omega_t,
    omega_t = |C_t| chi(C_t) / d,   d^2 = |G| / sum_t |omega_t|^2 / |C_t|.

Supported: C1, Cs, Ci, Cn, Cnv, Cnh, Dn, Dnh, Dnd, S2n, T, Td, Th, O, Oh, I, Ih.
Irreducible representations get Mulliken-style labels (A/B/E/T/G/H with g/u,
'/'' and 1/2 subscripts); for a few groups the numbering of labels can differ
from printed tables, but the characters themselves are exact up to rounding.
"""

from __future__ import annotations

import cmath
import csv
import io
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from functools import reduce

import numpy as np

TOL = 1e-6
PHI = (1 + 5 ** 0.5) / 2


# =============================================================================
# Symmetry operations
# =============================================================================
def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def rotation(axis, n: int, k: int = 1) -> np.ndarray:
    """C_n^k: rotation by 2 pi k / n about axis (right-hand rule)."""
    x, y, z = _unit(axis)
    t = 2 * math.pi * k / n
    c, s, C = math.cos(t), math.sin(t), 1 - math.cos(t)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def reflection(normal) -> np.ndarray:
    """sigma: reflection in the plane with the given normal."""
    v = _unit(normal)
    return np.eye(3) - 2 * np.outer(v, v)


def inversion() -> np.ndarray:
    return -np.eye(3)


def improper(axis, n: int, k: int = 1) -> np.ndarray:
    """S_n^k = (sigma_h C_n)^k."""
    return np.linalg.matrix_power(reflection(axis) @ rotation(axis, n), k)


def _canonical_axis(v: np.ndarray) -> np.ndarray:
    v = _unit(v)
    for c in v:
        if abs(c) > TOL:
            return v if c > 0 else -v
    return v


def _rational_turn(t: float, max_den: int = 60) -> Fraction:
    """Angle t (radians) as a fraction of a full turn in [0, 1)."""
    return Fraction(t / (2 * math.pi) % 1).limit_denominator(max_den) % 1


@dataclass
class Operation:
    matrix: np.ndarray
    kind: str                  # "E", "C", "i", "sigma", "S"
    n: int = 1                 # C_n^k / S_n^k
    k: int = 0
    axis: np.ndarray | None = None   # rotation axis or plane normal
    label: str = ""            # unique name in the group, set later

    @property
    def symbol(self) -> str:
        if self.kind in ("E", "i", "sigma"):
            return {"E": "E", "i": "i", "sigma": "σ"}[self.kind]
        base = f"{self.kind}{self.n}"
        return base if self.k == 1 else f"{base}^{self.k}"

    @property
    def is_proper(self) -> bool:
        return self.kind in ("E", "C")


def classify_operation(M: np.ndarray) -> Operation:
    det = np.linalg.det(M)
    R = M if det > 0 else -M                   # proper part: M = det * R
    if det > 0 and np.allclose(M, np.eye(3), atol=TOL):
        return Operation(M, "E")
    if det < 0 and np.allclose(M, -np.eye(3), atol=TOL):
        return Operation(M, "i")
    w, v = np.linalg.eig(R)
    axis = _canonical_axis(np.real(v[:, np.argmin(abs(w - 1))]))
    cos_t = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    A = (R - R.T) / 2
    sin_t = (A[2, 1] * axis[0] + A[0, 2] * axis[1] + A[1, 0] * axis[2])
    theta = math.atan2(sin_t, cos_t)
    if det > 0:
        f = _rational_turn(theta)
        return Operation(M, "C", f.denominator, f.numerator, axis)
    if abs(np.trace(M) - 1) < TOL:             # eigenvalues 1, 1, -1
        return Operation(M, "sigma", axis=axis)
    f = _rational_turn(theta + math.pi)        # -R(t) = sigma_h R(t + pi)
    return Operation(M, "S", f.denominator, f.numerator, axis)


# =============================================================================
# Group generation, Cayley table and classes
# =============================================================================
def _key(M: np.ndarray) -> tuple:
    return tuple(np.round(M, 6).ravel() + 0.0)


def generate(generators) -> list[np.ndarray]:
    """Closure of the generators under matrix multiplication."""
    elems = {_key(np.eye(3)): np.eye(3)}
    frontier = [np.eye(3)]
    gens = [np.asarray(g, dtype=float) for g in generators]
    while frontier:
        new = []
        for a in frontier:
            for g in gens:
                p = g @ a
                k = _key(p)
                if k not in elems:
                    elems[k] = p
                    new.append(p)
        frontier = new
        if len(elems) > 200:
            raise ValueError("generators do not generate a finite point group")
    return list(elems.values())


@dataclass
class ConjugacyClass:
    members: list[int]
    name: str = ""
    rep: Operation | None = None

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def header(self) -> str:
        return self.name if self.size == 1 else f"{self.size}{self.name}"


@dataclass
class Irrep:
    label: str
    characters: list[complex]      # one per class

    @property
    def dimension(self) -> int:
        return round(self.characters[0].real)


@dataclass
class PointGroup:
    name: str
    ops: list[Operation]
    table: list[list[int]]         # table[a][b] = index of ops[a] @ ops[b]
    classes: list[ConjugacyClass]
    irreps: list[Irrep] = field(default_factory=list)
    family: str = ""
    n: int = 0

    @property
    def order(self) -> int:
        return len(self.ops)

    def index(self, label: str) -> int:
        return next(i for i, o in enumerate(self.ops) if o.label == label)

    def multiply(self, a: str, b: str) -> str:
        """Label of a*b (apply b first, then a)."""
        return self.ops[self.table[self.index(a)][self.index(b)]].label

    def inverse(self, a: int) -> int:
        return self.table[a].index(0)

    # -- output ---------------------------------------------------------------
    def cayley_table(self) -> str:
        labels = [o.label for o in self.ops]
        w = max(map(len, labels)) + 1
        head = " " * w + "|" + "".join(f"{l:>{w}}" for l in labels)
        rows = [head, "-" * len(head)]
        for a, la in enumerate(labels):
            rows.append(f"{la:>{w}}|" + "".join(f"{labels[self.table[a][b]]:>{w}}"
                                                for b in range(self.order)))
        return "\n".join(rows)

    # -- CSV export -------------------------------------------------------------
    def cayley_rows(self) -> list[list[str]]:
        """Multiplication table as rows: the cell where row a meets column b is the
        solution a*b (apply b first, then a). First row/column hold the labels."""
        labels = [o.label for o in self.ops]
        rows = [[f"{self.name}: row*col"] + labels]
        for a, la in enumerate(labels):
            rows.append([la] + [labels[self.table[a][b]] for b in range(self.order)])
        return rows

    def character_rows(self) -> list[list[str]]:
        """Character table as rows: irreps down, classes across."""
        cells, eps = _format_characters(self)
        corner = self.name + (f" (ε = exp(2πi/{eps}))" if eps else "")
        rows = [[corner] + [c.header for c in self.classes]]
        rows += [[ir.label] + row for ir, row in zip(self.irreps, cells)]
        return rows

    def cayley_csv(self, path: str | None = None) -> str:
        return _write_csv(self.cayley_rows(), path)

    def character_csv(self, path: str | None = None) -> str:
        return _write_csv(self.character_rows(), path)

    def character_table(self) -> str:
        cells, eps = _format_characters(self)
        heads = [self.name] + [c.header for c in self.classes]
        body = [[ir.label] + row for ir, row in zip(self.irreps, cells)]
        widths = [max(len(r[j]) for r in [heads] + body) + 2 for j in range(len(heads))]
        line = lambda r: r[0].ljust(widths[0]) + "".join(c.rjust(w) for c, w in zip(r[1:], widths[1:]))
        out = [line(heads), "-" * sum(widths)] + [line(r) for r in body]
        if eps:
            out.append(f"ε = exp(2πi/{eps})")
        return "\n".join(out)


def _write_csv(rows: list[list[str]], path: str | None) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    text = buf.getvalue()
    if path:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    return text


def _conjugacy_classes(table: list[list[int]]) -> list[list[int]]:
    n = len(table)
    inv = [row.index(0) for row in table]
    seen, classes = set(), []
    for a in range(n):
        if a in seen:
            continue
        cls = sorted({table[table[g][a]][inv[g]] for g in range(n)})
        seen.update(cls)
        classes.append(cls)
    return classes


def _build(name: str, generators, family: str = "", n: int = 0) -> PointGroup:
    mats = generate(generators)
    ops = [classify_operation(M) for M in mats]
    index = {_key(M): i for i, M in enumerate(mats)}
    table = [[index[_key(a @ b)] for b in mats] for a in mats]
    classes = [ConjugacyClass(c) for c in _conjugacy_classes(table)]
    g = PointGroup(name, ops, table, classes, family=family, n=n)
    _name_classes(g)
    _sort(g)
    _label_operations(g)
    g.irreps = _character_table(g)
    _label_irreps(g)
    return g


# =============================================================================
# Naming classes (Schoenflies / Mulliken conventions)
# =============================================================================
def _parallel(a, b) -> bool:
    return a is not None and b is not None and abs(abs(float(np.dot(a, b))) - 1) < 1e-6


def _principal_axes(g: PointGroup) -> list[np.ndarray]:
    """Axes of the highest-order rotation; an S_2n axis wins if it is unique and of
    higher order than every proper rotation (S4, D2d, D4d, ...)."""
    def axes_of(ops):
        m = max(o.n for o in ops)
        out = []
        for o in ops:
            if o.n == m and not any(_parallel(o.axis, a) for a in out):
                out.append(o.axis)
        return m, out

    rots = [o for o in g.ops if o.kind == "C"]
    imps = [o for o in g.ops if o.kind == "S"]
    if imps:
        ms, sax = axes_of(imps)
        if len(sax) == 1 and (not rots or ms > max(o.n for o in rots)):
            return sax
    return axes_of(rots)[1] if rots else []


def _name_classes(g: PointGroup) -> None:
    principal = _principal_axes(g)
    unique_axis = len(principal) == 1
    z = principal[0] if unique_axis else None
    for c in g.classes:
        c.rep = min((g.ops[i] for i in c.members), key=lambda o: (o.k, o.label))
        c.name = c.rep.symbol
    seen_names = set()
    for c in g.classes:                     # e.g. T: 4C3 and 4C3^2 (inverse classes)
        if c.rep.kind in ("C", "S") and c.rep.n > 2 and c.name in seen_names:
            c.name = f"{c.rep.kind}{c.rep.n}^{c.rep.n - c.rep.k}"
        seen_names.add(c.name)

    # C2 classes: along a principal axis -> C2, otherwise C2', C2'' (first found = ')
    c2 = [c for c in g.classes if c.rep.kind == "C" and c.rep.n == 2]
    on_axis = [c for c in c2 if any(_parallel(c.rep.axis, a) for a in principal)]
    off_axis = [c for c in c2 if c not in on_axis]
    if not on_axis and len(off_axis) == 1 and not unique_axis:
        on_axis, off_axis = off_axis, []
    for c in on_axis:
        c.name = "C2"
    for j, c in enumerate(sorted(off_axis, key=lambda c: _gen_rank(g, c))):
        c.name = "C2" + "'" * (j + 1)
    if g.family in ("O", "Oh"):
        for c in on_axis:
            c.name = "C2"

    # reflections
    sig = [c for c in g.classes if c.rep.kind == "sigma"]
    c2_main = [c.rep.axis for c in on_axis]
    vertical = []
    for c in sig:
        nrm = c.rep.axis
        if g.family in ("I", "Ih"):
            c.name = "σ"
        elif any(_parallel(nrm, a) for a in principal) or (
                not unique_axis and any(_parallel(nrm, a) for a in c2_main)) or g.family == "Cs":
            c.name = "σh"
        else:
            vertical.append(c)
    vertical.sort(key=lambda c: _gen_rank(g, c))
    for j, c in enumerate(vertical):
        if g.family in ("Dnd", "Td", "Oh", "O"):
            c.name = "σd"
        elif g.family == "Dnh" and off_axis:
            # sigma_v contains a C2' axis, sigma_d bisects them
            c2p = [g.ops[i].axis for i in off_axis[0].members]
            c.name = "σv" if any(abs(float(np.dot(c.rep.axis, a))) < 1e-6 for a in c2p) else "σd"
        else:
            c.name = ["σv", "σd"][j] if len(vertical) <= 2 else "σv" + "'" * j
    if g.family in ("D2", "D2h", "C2v"):
        _name_d2(g)


def _gen_rank(g: PointGroup, c: ConjugacyClass) -> int:
    """Classes containing an element along x / in the xz plane come first."""
    for i in c.members:
        a = g.ops[i].axis
        if a is not None and (_parallel(a, (1, 0, 0)) or _parallel(a, (0, 1, 0))):
            return 0
    return 1


def _name_d2(g: PointGroup) -> None:
    axes = {"z": (0, 0, 1), "y": (0, 1, 0), "x": (1, 0, 0)}
    planes = {"xy": (0, 0, 1), "xz": (0, 1, 0), "yz": (1, 0, 0)}
    for c in g.classes:
        if c.rep.kind == "C":
            c.name = "C2(" + next(k for k, v in axes.items() if _parallel(c.rep.axis, v)) + ")"
        elif c.rep.kind == "sigma":
            c.name = "σ(" + next(k for k, v in planes.items() if _parallel(c.rep.axis, v)) + ")"


def _sort(g: PointGroup) -> None:
    principal = _principal_axes(g)

    def key(c: ConjugacyClass):
        o = c.rep
        on_principal = any(_parallel(o.axis, a) for a in principal) if o.axis is not None else False
        if o.kind == "E":
            return (0, 0, 0, 0, c.name)
        if o.kind == "C":
            return (1, 0 if on_principal else 1, -o.n, o.k, c.name)
        if o.kind == "i":
            return (2, 0, 0, 0, c.name)
        if o.kind == "S":
            return (3, 0 if on_principal else 1, -o.n, o.k, c.name)
        rank = {"σh": 0, "σv": 1, "σd": 2}.get(c.name.split("'")[0], 3)
        return (4, rank, 0, 0, c.name)

    g.classes.sort(key=key)
    order = [i for c in g.classes for i in c.members]
    remap = {old: new for new, old in enumerate(order)}
    g.ops = [g.ops[i] for i in order]
    g.table = [[remap[g.table[a][b]] for b in order] for a in order]
    for c in g.classes:
        c.members = sorted(remap[i] for i in c.members)


def _label_operations(g: PointGroup) -> None:
    for c in g.classes:
        base = c.name
        syms = [g.ops[i].symbol for i in c.members]
        for i, s in zip(c.members, syms):
            # keep the power (C3^2) but use the class name (C2', σv, ...)
            lab = base if g.ops[i].kind in ("sigma", "i", "E") or s == c.rep.symbol else \
                re.sub(r"^[A-Z]\d+", lambda m: base if base.startswith(m.group(0)) else m.group(0), s)
            g.ops[i].label = lab
        counts: dict[str, int] = {}
        for i in c.members:
            counts[g.ops[i].label] = counts.get(g.ops[i].label, 0) + 1
        seen: dict[str, int] = {}
        for i in c.members:
            l = g.ops[i].label
            if counts[l] > 1:
                seen[l] = seen.get(l, 0) + 1
                g.ops[i].label = f"{l}[{seen[l]}]"
    # labels from different classes must not collide (e.g. T: classes 4C3 and 4C3^2,
    # each containing rotations by +120 and -120 degrees about different axes)
    owner: dict[str, int] = {}
    clash = set()
    for t, c in enumerate(g.classes):
        for i in c.members:
            if owner.setdefault(g.ops[i].label, t) != t:
                clash.update({t, owner[g.ops[i].label]})
    for t in clash:
        c = g.classes[t]
        for j, i in enumerate(c.members, 1):
            g.ops[i].label = c.name if c.size == 1 else f"{c.name}[{j}]"


# =============================================================================
# Character table (Burnside's algorithm)
# =============================================================================
def _character_table(g: PointGroup) -> list[Irrep]:
    h, k = g.order, len(g.classes)
    cls_of = {}
    for t, c in enumerate(g.classes):
        for i in c.members:
            cls_of[i] = t
    # c[r][s][t] = #{(x, y) : x in C_r, y in C_s, x y = z} for a fixed z in C_t
    reps = [c.members[0] for c in g.classes]
    coeff = np.zeros((k, k, k))
    for r, cr in enumerate(g.classes):
        for s, cs in enumerate(g.classes):
            for x in cr.members:
                for y in cs.members:
                    z = g.table[x][y]
                    t = cls_of[z]
                    if z == reps[t]:
                        coeff[r, s, t] += 1
    rng = np.random.default_rng(12345)
    M = sum(rng.normal() * coeff[r] for r in range(k))
    _, vecs = np.linalg.eig(M)
    sizes = np.array([c.size for c in g.classes], dtype=float)
    irreps = []
    for j in range(k):
        w = vecs[:, j] / vecs[0, j]                       # omega_E = 1
        d = math.sqrt(h / float(np.sum(abs(w) ** 2 / sizes).real))
        chi = d * w / sizes
        chi = [complex(round(z.real, 9), round(z.imag, 9)) + 0j for z in chi]
        irreps.append(Irrep("", chi))
    irreps.sort(key=lambda ir: (ir.dimension, [-x.real for x in ir.characters], [x.imag for x in ir.characters]))
    return irreps


# =============================================================================
# Mulliken labels
# =============================================================================
def _label_irreps(g: PointGroup) -> None:
    def class_where(pred):
        return next((t for t, c in enumerate(g.classes) if pred(c)), None)

    principal = _principal_axes(g)
    unique = len(principal) == 1
    has_sh = any(c.name == "σh" for c in g.classes)
    inv = class_where(lambda c: c.rep.kind == "i")
    sh = class_where(lambda c: c.name == "σh") if (unique or g.family == "Cs") and inv is None else None
    rots = [(t, c) for t, c in enumerate(g.classes) if c.rep.kind == "C"]
    imps = [(t, c) for t, c in enumerate(g.classes) if c.rep.kind == "S"]
    max_c = max((c.rep.n for _, c in rots), default=1)
    max_s = max((c.rep.n for _, c in imps), default=1)
    if imps and max_s > max_c and not has_sh and inv is None:
        prin = next(t for t, c in imps if c.rep.n == max_s and c.rep.k == 1)
    else:
        prin = next((t for t, c in rots if c.rep.n == max_c and c.rep.k == 1), None)
    second = class_where(lambda c: c.name.startswith("C2'")) or \
        class_where(lambda c: c.name.startswith("σv")) or class_where(lambda c: c.name.startswith("σd"))

    # pair complex-conjugate 1-D irreps
    units, used = [], set()
    for a, ir in enumerate(g.irreps):
        if a in used:
            continue
        if any(abs(x.imag) > TOL for x in ir.characters):
            b = next(b for b in range(len(g.irreps)) if b not in used and b != a and all(
                abs(x - y.conjugate()) < 1e-6 for x, y in zip(ir.characters, g.irreps[b].characters)))
            used.update({a, b})
            units.append([a, b])
        else:
            used.add(a)
            units.append([a])

    def suffix(chi):
        s = ""
        if inv is not None:
            s += "g" if chi[inv].real > 0 else "u"
        if sh is not None:
            s += "'" if chi[sh].real > 0 else "''"
        return s

    def real_at(chi, t):
        return 0.0 if t is None else chi[t].real

    groups: dict[str, list] = {}
    for u in units:
        chi = g.irreps[u[0]].characters
        dim = g.irreps[u[0]].dimension * len(u)
        if dim == 1:
            letter = "A" if (prin is None or not unique or chi[prin].real > 0) else "B"
        else:
            letter = {2: "E", 3: "T", 4: "G", 5: "H"}[dim]
        groups.setdefault((letter, suffix(chi)), []).append(u)

    for (letter, suf), us in groups.items():
        if len(us) > 1:
            if letter in "AB":
                us.sort(key=lambda u: (-real_at(g.irreps[u[0]].characters, second),))
            else:
                us.sort(key=lambda u: (-sum(real_at(g.irreps[x].characters, prin) for x in u),
                                       -real_at(g.irreps[u[0]].characters, second)))
        for num, u in enumerate(us, 1):
            idx = str(num) if len(us) > 1 else ""
            sub = idx + suf
            if len(u) == 2:
                # ¹E: positive imaginary part at the principal operation
                a, b = u
                if prin is not None and g.irreps[a].characters[prin].imag < 0:
                    a, b = b, a
                g.irreps[a].label, g.irreps[b].label = f"¹{letter}{sub}", f"²{letter}{sub}"
            else:
                g.irreps[u[0]].label = f"{letter}{sub}"
    if g.family in ("D2", "D2h"):
        _label_d2(g)
    order = {id(ir): n for n, ir in enumerate(g.irreps)}
    g.irreps.sort(key=lambda ir: (_label_rank(ir.label), order[id(ir)]))


def _label_d2(g: PointGroup) -> None:
    cz = next(t for t, c in enumerate(g.classes) if c.name == "C2(z)")
    cy = next(t for t, c in enumerate(g.classes) if c.name == "C2(y)")
    cx = next(t for t, c in enumerate(g.classes) if c.name == "C2(x)")
    for ir in g.irreps:
        sig = (ir.characters[cz].real > 0, ir.characters[cy].real > 0, ir.characters[cx].real > 0)
        base = {(True, True, True): "A", (True, False, False): "B1",
                (False, True, False): "B2", (False, False, True): "B3"}[sig]
        ir.label = base + ("" if g.family == "D2" else ir.label[-1])


def _label_rank(label: str):
    m = re.match(r"([¹²]?)([A-Z])(\d*)(g|u)?('*)", label)
    pre, L, num, gu, prime = m.groups()
    return (len(prime or ""), gu == "u", "ABETGH".index(L) if L in "ABETGH" else 9,
            int(num or 0), {"": 0, "¹": 1, "²": 2}[pre])


# =============================================================================
# Formatting characters
# =============================================================================
_NAMED = [(PHI, "φ"), (-PHI, "-φ"), (PHI - 1, "φ-1"), (1 - PHI, "1-φ"),
          (2 ** 0.5, "√2"), (-(2 ** 0.5), "-√2"), (3 ** 0.5, "√3"), (-(3 ** 0.5), "-√3")]


def _format_characters(g: PointGroup) -> tuple[list[list[str]], int]:
    dens = []
    for ir in g.irreps:
        for z in ir.characters:
            if abs(z.imag) > TOL:
                dens.append(_rational_turn(cmath.phase(z)).denominator)
    m = reduce(lambda a, b: a * b // math.gcd(a, b), dens, 1)

    def fmt(z: complex) -> str:
        if abs(z.imag) > TOL:
            if abs(abs(z) - 1) < 1e-6:
                k = int(_rational_turn(cmath.phase(z)) * m)
                return "ε" if k == 1 else f"ε^{k}"
            if abs(z.real) < TOL:
                return f"{z.imag:.3g}i"
            return f"{z.real:.3g}{z.imag:+.3g}i"
        x = z.real
        if abs(x - round(x)) < 1e-6:
            return str(int(round(x)))
        for v, s in _NAMED:
            if abs(x - v) < 1e-6:
                return s
        return f"{x:.3f}"

    return [[fmt(z) for z in ir.characters] for ir in g.irreps], (m if dens else 0)


# =============================================================================
# Named groups
# =============================================================================
Z_AXIS, X_AXIS = (0, 0, 1), (1, 0, 0)


def point_group(name: str) -> PointGroup:
    """Build a point group from its Schoenflies symbol, e.g. 'C3v', 'D4h', 'Td', 'Oh'."""
    s = name.strip()
    fixed = {
        "C1": ([], "C1"), "Cs": ([reflection(Z_AXIS)], "Cs"), "Ci": ([inversion()], "Ci"),
        "T": ([rotation(Z_AXIS, 2), rotation((1, 1, 1), 3)], "T"),
        "Td": ([rotation(Z_AXIS, 2), rotation((1, 1, 1), 3), reflection((1, -1, 0))], "Td"),
        "Th": ([rotation(Z_AXIS, 2), rotation((1, 1, 1), 3), inversion()], "Th"),
        "O": ([rotation(Z_AXIS, 4), rotation((1, 1, 1), 3)], "O"),
        "Oh": ([rotation(Z_AXIS, 4), rotation((1, 1, 1), 3), inversion()], "Oh"),
        "I": ([rotation((0, 1, PHI), 5), rotation((1, 1, 1), 3)], "I"),
        "Ih": ([rotation((0, 1, PHI), 5), rotation((1, 1, 1), 3), inversion()], "Ih"),
    }
    if s in fixed:
        gens, fam = fixed[s]
        return _build(s, gens, fam)
    m = re.fullmatch(r"([CDS])(\d+)([vhd]?)", s)
    if not m:
        raise ValueError(f"unknown point group {name!r}")
    L, n, t = m.group(1), int(m.group(2)), m.group(3)
    if n < 1:
        raise ValueError("n must be >= 1")
    cn = rotation(Z_AXIS, n)
    if L == "C":
        if t == "":
            return _build(s, [cn], "Cn", n)
        if t == "v":
            return _build(s, [cn, reflection((0, 1, 0))], "C2v" if n == 2 else "Cnv", n)
        if t == "h":
            return _build(s, [cn, reflection(Z_AXIS)], "Cnh", n)
    if L == "D" and n >= 2:
        c2 = rotation(X_AXIS, 2)
        if t == "":
            return _build(s, [cn, c2], "D2" if n == 2 else "Dn", n)
        if t == "h":
            return _build(s, [cn, c2, reflection(Z_AXIS)], "D2h" if n == 2 else "Dnh", n)
        if t == "d":
            a = math.pi / (2 * n) + math.pi / 2          # plane bisecting two C2' axes
            return _build(s, [cn, c2, reflection((math.cos(a), math.sin(a), 0))], "Dnd", n)
    if L == "S" and t == "" and n % 2 == 0 and n >= 2:
        return _build(s, [improper(Z_AXIS, n)], "S2n", n)
    raise ValueError(f"unknown point group {name!r}")


def orthogonality_ok(g: PointGroup) -> bool:
    """Row and column orthogonality relations of the character table."""
    X = np.array([ir.characters for ir in g.irreps])
    sizes = np.array([c.size for c in g.classes])
    rows = (X * sizes) @ X.conj().T
    cols = X.conj().T @ X
    return (np.allclose(rows, g.order * np.eye(len(g.irreps)), atol=1e-6)
            and np.allclose(cols, np.diag(g.order / sizes), atol=1e-6))


if __name__ == "__main__":
    import argparse
    import os

    ap = argparse.ArgumentParser(description="Point group multiplication and character tables")
    ap.add_argument("groups", nargs="*", default=["C3v"], help="Schoenflies symbols, e.g. C3v D4h Td")
    ap.add_argument("--csv", metavar="DIR", help="write <group>_multiplication.csv and "
                                                  "<group>_characters.csv into DIR")
    args = ap.parse_args()
    if args.csv:
        os.makedirs(args.csv, exist_ok=True)
        for nm in args.groups:
            G = point_group(nm)
            for kind, fn in (("multiplication", G.cayley_csv), ("characters", G.character_csv)):
                path = os.path.join(args.csv, f"{G.name}_{kind}.csv")
                fn(path)
                print("wrote", path)
        raise SystemExit
    for nm in args.groups:
        G = point_group(nm)
        print(f"Point group {G.name}  (order {G.order}, {len(G.classes)} classes)\n")
        if G.order <= 24:
            print("Multiplication table (row * column = apply column first, then row):")
            print(G.cayley_table(), "\n")
        print("Character table:")
        print(G.character_table(), "\n")
