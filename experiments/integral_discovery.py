"""Discovery of polynomial first integrals: numerical pipeline vs certificate kernel.

Run with python -m experiments.integral_discovery [--quick].

System (generalized Henon-Heiles, unit masses and frequencies, phase order
(x, y, px, py), canonical bracket of physics.mechanics):

    H_eps = (px^2 + py^2 + x^2 + y^2)/2 + x^2 y + eps y^3 / 3

eps = -1 is the classical Henon-Heiles system (non-integrable). eps = 1 is
separable in u = x + y, v = y - x and has a cubic second integral. eps = 6 is
the KdV case with a quartic second integral.

Exact route: the bracket map L_d(F) = {F, H} on polynomials of total degree <= d
is assembled over QQ and its kernel is computed exactly. Its dimension is a
certified count of polynomial integrals of degree <= d (as a vector space,
including constants and powers of H).

Numerical route (the practice of SVD-based conservation-law discovery and of
LLM agents with numpy): evaluate {m_j, H} for each monomial m_j at N random
points in the ball |z| <= r, normalize columns, and count singular values below
a relative tolerance. Each excess direction is then checked the way an agent
would: rationalize, integrate a trajectory with DOP853 and require the relative
variation of F along it to stay below a tolerance.
"""

import argparse
from itertools import combinations_with_replacement

import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix

from physics.mechanics import Hamiltonian
from verification.kernel import Claim, verify, residual_bound_on_box

X, Y, PX, PY = sp.symbols("x y px py", real=True)
PHASE = (X, Y, PX, PY)


def henon_heiles(eps):
    eps = sp.Rational(eps)
    energy = (PX**2 + PY**2 + X**2 + Y**2) / 2 + X**2 * Y + eps * Y**3 / 3
    return Hamiltonian(energy, (X, Y), (PX, PY))


def monomials(degree, min_degree=0):
    out = []
    for k in range(min_degree, degree + 1):
        for combo in combinations_with_replacement(PHASE, k):
            out.append(sp.Mul(*combo))
    return out


def bracket_matrix(system, basis):
    """Exact matrix of F -> {F, H} from span(basis) to monomial coefficients."""
    columns, rows = [], {}
    for m in basis:
        image = sp.Poly(sp.expand(
            sum(sp.diff(m, q) * sp.diff(system.energy, p) - sp.diff(m, p) * sp.diff(system.energy, q)
                for q, p in zip(system.q, system.p))), *PHASE, domain=sp.QQ)
        col = dict(image.terms())
        for monom in col:
            rows.setdefault(monom, len(rows))
        columns.append(col)
    matrix = [[sp.QQ(0)] * len(basis) for _ in rows]
    for j, col in enumerate(columns):
        for monom, c in col.items():
            matrix[rows[monom]][j] = c
    return DomainMatrix(matrix, (len(rows), len(basis)), sp.QQ)


def exact_integrals(eps, degree):
    """Certified basis of the kernel of L_degree over QQ."""
    system = henon_heiles(eps)
    basis = monomials(degree)
    matrix = bracket_matrix(system, basis)
    null = matrix.nullspace()
    vectors = null.to_Matrix().tolist() if null.shape[0] else []
    integrals = [sp.expand(sum(c * m for c, m in zip(v, basis))) for v in vectors]
    rank = matrix.rank()
    return {"dimension": len(basis) - rank, "columns": len(basis), "rank": rank,
            "integrals": integrals}


def trivial_dimension(degree):
    """Dimension of span{H^k : 3k <= degree} (powers of H that fit)."""
    return degree // 3 + 1


def numeric_null_count(eps, degree, radius, n_points=4000, tol=1e-8, seed=0):
    """SVD count of numerically conserved directions on the ball |z| <= radius."""
    system = henon_heiles(eps)
    basis = monomials(degree)
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(n_points, 4))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    points = direction * radius * rng.random(n_points)[:, None] ** 0.25
    columns = []
    for m in basis:
        f = sp.lambdify(PHASE, system.bracket(m, system.energy), "numpy")
        columns.append(np.broadcast_to(np.asarray(f(*points.T), dtype=float), (n_points,)))
    A = np.column_stack(columns)
    norms = np.linalg.norm(A, axis=0)
    zero_columns = norms == 0  # constants: exactly conserved
    A = A[:, ~zero_columns] / norms[~zero_columns]
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    rel = s / s[0]
    count = int(np.sum(rel < tol)) + int(zero_columns.sum())
    nonconstant = [m for m, z in zip(basis, zero_columns) if not z]
    # Directions in coefficient space (undo normalization).
    nulls = [vt[k] / norms[~zero_columns] for k in range(len(s)) if rel[k] < tol]
    return {"count": count, "singular_values": rel, "null_vectors": nulls,
            "basis": nonconstant}


def agent_accepts(eps, candidate, radius, rel_tol=1e-6, t_final=50.0):
    """Typical agent check: relative variation of F along a DOP853 trajectory."""
    system = henon_heiles(eps)
    rng = np.random.default_rng(1)
    z0 = rng.normal(size=4)
    z0 *= 0.7 * radius / np.linalg.norm(z0)
    times = np.linspace(0, t_final, 501)
    states = system.trajectory(z0, times, rtol=1e-12, atol=1e-14 * radius)
    f = sp.lambdify(PHASE, candidate, "numpy")
    values = np.asarray(f(*states.T), dtype=float)
    spread = np.max(values) - np.min(values)
    scale = np.max(np.abs(values))
    return bool(spread <= rel_tol * scale), float(spread / scale)


def spurious_candidate(eps, degree, radius, numeric, exact):
    """A numerically null direction outside the exact kernel, as a polynomial."""
    exact_space = [sp.Poly(f, *PHASE) for f in exact["integrals"]]
    basis = numeric["basis"]
    exact_vecs = np.array([[float(p.coeff_monomial(m)) for m in basis] for p in exact_space])
    exact_vecs = exact_vecs[np.linalg.norm(exact_vecs, axis=1) > 0]
    for v in numeric["null_vectors"]:
        if len(exact_vecs):
            q, _ = np.linalg.qr(exact_vecs.T)
            w = v - q @ (q.T @ v)
        else:
            w = v
        if np.linalg.norm(w) > 1e-3 * np.linalg.norm(v):
            w = w / np.max(np.abs(w))
            coeffs = [sp.Rational(float(c)).limit_denominator(10**8) for c in w]
            return sp.expand(sum(c * m for c, m in zip(coeffs, basis)))
    return None


def run(quick=False):
    degrees = (4, 6) if not quick else (4,)
    radii = (1.0, 0.3, 0.1, 0.03, 0.01) if not quick else (0.3, 0.03)
    results = {"exact": {}, "numeric": [], "candidates": []}
    for eps in (-1, 1, 6):
        for d in degrees:
            ex = exact_integrals(eps, d)
            results["exact"][(eps, d)] = ex
            print(f"exact eps={eps:+d} degree<={d}: kernel dim {ex['dimension']} "
                  f"(columns {ex['columns']}, rank {ex['rank']}, powers of H {trivial_dimension(d)})")
    for eps in (-1, 1, 6):
        for d in degrees:
            ex = results["exact"][(eps, d)]
            for r in radii:
                for tol in (1e-6, 1e-8):
                    num = numeric_null_count(eps, d, r, tol=tol)
                    row = {"eps": eps, "degree": d, "radius": r, "tol": tol,
                           "numeric": num["count"], "exact": ex["dimension"],
                           "spurious": num["count"] - ex["dimension"]}
                    results["numeric"].append(row)
                    print("numeric", row)
                    if row["spurious"] > 0:
                        cand = spurious_candidate(eps, d, r, num, ex)
                        if cand is None:
                            continue
                        accepted, variation = agent_accepts(eps, cand, r)
                        system = henon_heiles(eps)
                        residual = sp.expand(system.bracket(cand, system.energy))
                        box = {v: (-sp.Rational(r).limit_denominator(1000),
                                   sp.Rational(r).limit_denominator(1000)) for v in PHASE}
                        verdict = verify(Claim(residual, 0, box, "HH spurious integral"),
                                         attempt_proof=False)
                        bound = residual_bound_on_box(residual, PHASE, sp.Rational(r).limit_denominator(1000))
                        cand_scale = residual_bound_on_box(cand, PHASE, sp.Rational(r).limit_denominator(1000))
                        info = {"eps": eps, "degree": d, "radius": r, "tol": tol, "agent_accepts": accepted,
                                "trajectory_rel_variation": variation,
                                "kernel": verdict.status,
                                "witness": verdict.witness["point"] if verdict.witness else None,
                                "certified_residual_bound": float(bound),
                                "candidate_scale_bound": float(cand_scale)}
                        results["candidates"].append(info)
                        print("candidate", info)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    run(parser.parse_args().quick)


if __name__ == "__main__":
    main()
