"""Exact polynomial algebra over Fractions for benchmark oracles.

Deliberately self-contained: no SymPy and no import of `verification` or
`physics`, so that ground truth shares no code with any system under test.
A polynomial in phase variables (x, y, px, py) is a dict {exponent tuple:
Fraction}. Canonical pairs are (x, px) and (y, py); {f, g} = sum f_q g_p - f_p g_q.
"""

from fractions import Fraction
from itertools import combinations_with_replacement

NV = 4
NAMES = ("x", "y", "px", "py")
PAIRS = ((0, 2), (1, 3))


def clean(p):
    return {e: Fraction(c) for e, c in p.items() if c}


def add(*ps):
    out = {}
    for p in ps:
        for e, c in p.items():
            out[e] = out.get(e, 0) + c
    return clean(out)


def scale(p, s):
    return clean({e: c * s for e, c in p.items()})


def mul(a, b):
    out = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            e = tuple(i + j for i, j in zip(ea, eb))
            out[e] = out.get(e, 0) + ca * cb
    return clean(out)


def power(p, n):
    out = {(0,) * NV: Fraction(1)}
    for _ in range(n):
        out = mul(out, p)
    return out


def var(i):
    e = [0] * NV
    e[i] = 1
    return {tuple(e): Fraction(1)}


def const(c):
    return clean({(0,) * NV: Fraction(c)})


def diff(p, i):
    out = {}
    for e, c in p.items():
        if e[i]:
            f = list(e)
            f[i] -= 1
            out[tuple(f)] = out.get(tuple(f), 0) + c * e[i]
    return clean(out)


def bracket(f, g):
    terms = []
    for q, p in PAIRS:
        terms.append(mul(diff(f, q), diff(g, p)))
        terms.append(scale(mul(diff(f, p), diff(g, q)), -1))
    return add(*terms)


def degree(p):
    return max((sum(e) for e in p), default=-1)


def truncate(p, max_degree):
    return {e: c for e, c in p.items() if sum(e) <= max_degree}


def evaluate(p, point):
    total = Fraction(0)
    for e, c in p.items():
        term = c
        for v, k in zip(point, e):
            term *= Fraction(v) ** k
        total += term
    return total


def box_bound(p, radius):
    """Exact upper bound of |p| on the box max|z_i| <= radius."""
    radius = Fraction(radius)
    return sum(abs(c) * radius ** sum(e) for e, c in p.items())


def monomials(max_degree, min_degree=0):
    out = []
    for k in range(min_degree, max_degree + 1):
        for combo in combinations_with_replacement(range(NV), k):
            e = [0] * NV
            for i in combo:
                e[i] += 1
            out.append(tuple(e))
    return out


def to_string(p):
    if not p:
        return "0"
    parts = []
    for e, c in sorted(p.items(), key=lambda t: (sum(t[0]), t[0])):
        mono = "*".join(f"{n}**{k}" if k > 1 else n for n, k in zip(NAMES, e) if k)
        coeff = f"({c})" if c.denominator != 1 or c < 0 else str(c)
        parts.append(coeff if not mono else f"{coeff}*{mono}")
    return " + ".join(parts)


# -------------------------------------------------------------- linear algebra

def rref(rows, ncols):
    """Reduced row echelon form over Q; returns (matrix, pivot columns)."""
    A = [list(map(Fraction, r)) for r in rows]
    pivots, r = [], 0
    for c in range(ncols):
        piv = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = 1 / A[r][c]
        A[r] = [a * inv for a in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        pivots.append(c)
        r += 1
    return A[:r], pivots


def nullspace(rows, ncols):
    R, pivots = rref(rows, ncols)
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for f in free:
        v = [Fraction(0)] * ncols
        v[f] = Fraction(1)
        for row, pc in zip(R, pivots):
            v[pc] = -row[f]
        basis.append(v)
    return basis


def bracket_operator(h, max_degree, min_degree=0, output_max_degree=None):
    """Matrix of F -> {F, h} (optionally truncated) on monomials of given degrees."""
    cols = monomials(max_degree, min_degree)
    images = []
    for m in cols:
        im = bracket({m: Fraction(1)}, h)
        if output_max_degree is not None:
            im = truncate(im, output_max_degree)
        images.append(im)
    row_keys = sorted({e for im in images for e in im})
    index = {e: i for i, e in enumerate(row_keys)}
    rows = [[Fraction(0)] * len(cols) for _ in row_keys]
    for j, im in enumerate(images):
        for e, c in im.items():
            rows[index[e]][j] = c
    return rows, cols


def integral_dimension(h, max_degree):
    """Exact dim of {F : deg F <= max_degree, {F, h} = 0} (constants included)."""
    rows, cols = bracket_operator(h, max_degree)
    if not rows:
        return len(cols)
    _, pivots = rref(rows, len(cols))
    return len(cols) - len(pivots)


def integrals(h, max_degree):
    rows, cols = bracket_operator(h, max_degree)
    return [clean(dict(zip(cols, v))) for v in nullspace(rows, len(cols))]


def gradient_rank_at(polys, point):
    """Exact rank of the Jacobian of polys at a rational point."""
    rows = [[evaluate(diff(p, i), point) for i in range(NV)] for p in polys]
    _, pivots = rref(rows, NV)
    return len(pivots)
