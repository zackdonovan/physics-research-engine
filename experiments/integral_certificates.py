"""Export and independently check exact certificates for polynomial integrals.

Run with python -m experiments.integral_certificates [--check-only].

For H_eps and degree bound d, the certificate states rank(L_d) = r and
dim ker(L_d) = n - r for the bracket map L_d(F) = {F, H} on the n monomials of
degree <= d. It consists of
  * a list of r row and r column indices whose square minor is nonsingular
    (rank >= r), and
  * n - r linearly independent rational kernel vectors (nullity >= n - r).
Together these force equality. The checker below rebuilds L_d from scratch with
its own polynomial arithmetic on dicts (no SymPy) and uses Fraction Gaussian
elimination, so it shares no code with the exporter.
"""

import argparse
from fractions import Fraction
from itertools import combinations_with_replacement
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "research" / "arch-001" / "certificates"
NVARS = 4  # x, y, px, py


# ------------------------------------------------------- independent checker

def _monomials(degree):
    out = []
    for k in range(degree + 1):
        for combo in combinations_with_replacement(range(NVARS), k):
            e = [0] * NVARS
            for i in combo:
                e[i] += 1
            out.append(tuple(e))
    return out


def _hamiltonian(eps):
    # (px^2+py^2+x^2+y^2)/2 + x^2 y + eps y^3/3 as {exponent: coefficient}
    h = {(0, 0, 2, 0): Fraction(1, 2), (0, 0, 0, 2): Fraction(1, 2),
         (2, 0, 0, 0): Fraction(1, 2), (0, 2, 0, 0): Fraction(1, 2),
         (2, 1, 0, 0): Fraction(1), (0, 3, 0, 0): Fraction(eps, 3)}
    return {k: v for k, v in h.items() if v}


def _diff(poly, i):
    out = {}
    for e, c in poly.items():
        if e[i]:
            f = list(e)
            f[i] -= 1
            out[tuple(f)] = out.get(tuple(f), 0) + c * e[i]
    return out


def _mul(a, b):
    out = {}
    for ea, ca in a.items():
        for eb, cb in b.items():
            e = tuple(x + y for x, y in zip(ea, eb))
            out[e] = out.get(e, 0) + ca * cb
    return out


def _bracket(f, g):
    """{f, g} with q = (x, y) at indices 0, 1 and p = (px, py) at 2, 3."""
    out = {}
    for q, p in ((0, 2), (1, 3)):
        for sign, (a, b) in ((1, (_diff(f, q), _diff(g, p))), (-1, (_diff(f, p), _diff(g, q)))):
            for e, c in _mul(a, b).items():
                out[e] = out.get(e, 0) + sign * c
    return {e: c for e, c in out.items() if c}


def _matrix(eps, degree):
    cols = _monomials(degree)
    h = _hamiltonian(eps)
    images = [_bracket({m: Fraction(1)}, h) for m in cols]
    rows = sorted({e for im in images for e in im})
    index = {e: i for i, e in enumerate(rows)}
    M = [[Fraction(0)] * len(cols) for _ in rows]
    for j, im in enumerate(images):
        for e, c in im.items():
            M[index[e]][j] = c
    return rows, cols, M


def _det_nonzero(square):
    A = [row[:] for row in square]
    n = len(A)
    for k in range(n):
        piv = next((i for i in range(k, n) if A[i][k] != 0), None)
        if piv is None:
            return False
        A[k], A[piv] = A[piv], A[k]
        for i in range(k + 1, n):
            if A[i][k]:
                f = A[i][k] / A[k][k]
                A[i] = [a - f * b for a, b in zip(A[i], A[k])]
    return True


def _rank(vectors):
    A = [v[:] for v in vectors]
    rank, ncols = 0, len(A[0]) if A else 0
    for c in range(ncols):
        piv = next((i for i in range(rank, len(A)) if A[i][c] != 0), None)
        if piv is None:
            continue
        A[rank], A[piv] = A[piv], A[rank]
        for i in range(len(A)):
            if i != rank and A[i][c]:
                f = A[i][c] / A[rank][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[rank])]
        rank += 1
    return rank


def check(cert):
    rows, cols, M = _matrix(cert["eps"], cert["degree"])
    assert [list(c) for c in cols] == cert["column_monomials"], "column order differs"
    assert [list(r) for r in rows] == cert["row_monomials"], "row order differs"
    r = cert["rank"]
    minor = [[M[i][j] for j in cert["minor_cols"]] for i in cert["minor_rows"]]
    assert len(cert["minor_rows"]) == len(cert["minor_cols"]) == r
    assert _det_nonzero(minor), "minor is singular"
    kernel = [[Fraction(c) for c in v] for v in cert["kernel_vectors"]]
    for v in kernel:
        assert all(sum(M[i][j] * v[j] for j in range(len(cols))) == 0 for i in range(len(rows)))
    assert _rank(kernel) == len(kernel) == len(cols) - r
    return True


# ------------------------------------------------------------- exporter

def export(eps, degree):
    import sympy as sp
    from sympy.polys.matrices import DomainMatrix
    from experiments.integral_discovery import PHASE, bracket_matrix, henon_heiles, monomials

    system = henon_heiles(eps)
    basis = monomials(degree)
    M = bracket_matrix(system, basis)
    # Rebuild a row order matching the checker (sorted exponent tuples).
    dense = M.to_Matrix()
    images = [sp.Poly(sp.expand(system.bracket(m, system.energy)), *PHASE) for m in basis]
    rows = sorted({mon for p in images if not p.is_zero for mon in p.monoms()})
    A = sp.Matrix(len(rows), len(basis), lambda i, j: images[j].coeff_monomial(rows[i]))
    D = DomainMatrix.from_Matrix(A).convert_to(sp.QQ)
    _, pivot_cols = D.rref()
    sub = DomainMatrix.from_Matrix(A[:, list(pivot_cols)].T).convert_to(sp.QQ)
    _, pivot_rows = sub.rref()
    null = D.nullspace()
    kernel = null.to_Matrix().tolist() if null.shape[0] else []
    exps = [tuple(sp.Poly(m, *PHASE).monoms()[0]) if m != 1 else (0,) * 4 for m in basis]
    del dense
    return {
        "system": "H = (px^2+py^2+x^2+y^2)/2 + x^2 y + eps y^3/3; order (x,y,px,py)",
        "eps": eps, "degree": degree, "rank": len(pivot_cols),
        "nullity": len(basis) - len(pivot_cols),
        "column_monomials": [list(e) for e in exps],
        "row_monomials": [list(r) for r in rows],
        "minor_rows": list(pivot_rows), "minor_cols": list(pivot_cols),
        "kernel_vectors": [[str(c) for c in v] for v in kernel],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for eps in (-1, 1, 6):
        for degree in (4, 6):
            path = OUT / f"hh_eps{eps:+d}_deg{degree}.json"
            if not args.check_only:
                path.write_text(json.dumps(export(eps, degree)))
            cert = json.loads(path.read_text())
            check(cert)
            print(f"{path.name}: rank {cert['rank']}, nullity {cert['nullity']} checked")


if __name__ == "__main__":
    main()
