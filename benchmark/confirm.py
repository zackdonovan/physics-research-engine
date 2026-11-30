"""Second, independent confirmation of reference labels before freezing.

Families whose reference comes from exact Fraction computation are reconfirmed
here with an independent route: SymPy exact linear algebra for integral
dimensions, SymPy series for coefficients, the Christoffel-symbol definition
for curvature, and exact or 100-digit evaluation for claims. A task is kept
only when both routes agree.
"""

from fractions import Fraction

import mpmath
import sympy as sp

from benchmark import polynomials as P

X = sp.symbols("x y px py", real=True)


def _sympy_poly(text):
    return sp.sympify(text, locals={n: s for n, s in zip(P.NAMES, X)})


def _integral_dim_sympy(h_text, degree):
    from itertools import combinations_with_replacement
    from sympy.polys.matrices import DomainMatrix
    h = _sympy_poly(h_text)
    basis = [sp.Mul(*c) for k in range(degree + 1) for c in combinations_with_replacement(X, k)]
    images = [sp.Poly(sp.expand(sp.diff(m, X[0]) * sp.diff(h, X[2]) - sp.diff(m, X[2]) * sp.diff(h, X[0])
                                + sp.diff(m, X[1]) * sp.diff(h, X[3]) - sp.diff(m, X[3]) * sp.diff(h, X[1])), *X)
              for m in basis]
    rows = sorted({mon for p in images if not p.is_zero for mon in p.monoms()})
    M = sp.Matrix(len(rows), len(basis), lambda i, j: images[j].coeff_monomial(rows[i]))
    return len(basis) - DomainMatrix.from_Matrix(M).convert_to(sp.QQ).rank()


def _christoffel_scalar(f_text, names):
    coords = sp.symbols(names, real=True)
    coords = coords if isinstance(coords, tuple) else (coords,)
    f = sp.sympify(f_text, locals={str(c): c for c in coords})
    n = len(coords)
    g = sp.eye(n) * f
    gi = g.inv()
    G = [[[sp.simplify(sum(gi[a, d] * (sp.diff(g[d, b], coords[c]) + sp.diff(g[d, c], coords[b])
                                         - sp.diff(g[b, c], coords[d])) for d in range(n)) / 2)
           for c in range(n)] for b in range(n)] for a in range(n)]
    def riem(a, b, c, d):
        return (sp.diff(G[a][d][b], coords[c]) - sp.diff(G[a][c][b], coords[d])
                + sum(G[a][c][e] * G[e][d][b] - G[a][d][e] * G[e][c][b] for e in range(n)))
    ricci = sp.Matrix(n, n, lambda b, d: sum(riem(a, b, a, d) for a in range(n)))
    return sp.cancel(sp.together(sum(gi[i, j] * ricci[i, j] for i in range(n) for j in range(n)))), coords


def _claim_value(task):
    loc = {"Max": sp.Max, "Sum": sp.Sum, "Integral": sp.Integral, "factorial": sp.factorial}
    syms = {s: sp.Symbol(s, real=True) for s in ("x", "v", "n", "k")}
    lhs = sp.sympify(task["inputs"]["lhs"], locals={**loc, **syms})
    rhs = sp.sympify(task["inputs"]["rhs"], locals={**loc, **syms})
    return lhs, rhs, syms


def confirm(family, task, ref):
    """Return (ok, note). ok means the independent route agrees with the label."""
    if family == "hidden_integrable":
        return _integral_dim_sympy(task["inputs"]["H"], 4) == ref["value"], "sympy rank"
    if family == "approximate_invariant":
        return _integral_dim_sympy(task["inputs"]["H"], 3) == 2, "no exact cubic integral (sympy rank)"
    if family == "curvature":
        R, coords = _christoffel_scalar(task["inputs"]["f"], ref["variables"])
        target = sp.sympify(ref["value"], locals={str(c): c for c in coords})
        return sp.cancel(R - target) == 0, "Christoffel definition"
    if family == "finite_sum":
        k = sp.Symbol("k", integer=True)
        term = sp.sympify(ref_term(task), locals={"k": k})
        vals = [sum(term.subs(k, j) for j in range(1, m + 1)) for m in range(len(ref["values"]))]
        n = sp.Symbol("n", integer=True, nonnegative=True)
        closed = sp.sympify(ref["closed_form"], locals={"n": n})
        closed_ok = all(sp.simplify(closed.subs(n, m) - sp.Rational(v)) == 0 for m, v in enumerate(ref["values"]))
        return (closed_ok and [sp.Rational(v) for v in ref["values"]] == [sp.Rational(v) for v in vals],
                "direct summation; reference closed form agrees at n = 0..40")
    if family == "series_coefficient":
        x = sp.Symbol("x")
        f = sp.sympify(task["inputs"]["f"], locals={"x": x})
        c = sp.series(f, x, 0, task["inputs"]["k"] + 1).removeO().coeff(x, task["inputs"]["k"])
        return sp.Rational(c) == sp.Rational(ref["value"]), "sympy series"
    if family == "conservation_claim":
        h = P.clean({m: Fraction(int(c.p), int(c.q)) for m, c in sp.Poly(_sympy_poly(task["inputs"]["H"]), *X).terms()})
        f = P.clean({m: Fraction(int(c.p), int(c.q)) for m, c in sp.Poly(_sympy_poly(task["inputs"]["F"]), *X).terms()})
        hs, fs = _sympy_poly(task["inputs"]["H"]), _sympy_poly(task["inputs"]["F"])
        res = sp.expand(sp.diff(fs, X[0]) * sp.diff(hs, X[2]) - sp.diff(fs, X[2]) * sp.diff(hs, X[0])
                        + sp.diff(fs, X[1]) * sp.diff(hs, X[3]) - sp.diff(fs, X[3]) * sp.diff(hs, X[1]))
        if ref["value"] == "TRUE":
            return res == 0, "sympy bracket"
        del h, f
        r = sp.Rational(1, 20)
        bound = lambda e: sum(abs(c) * r ** sum(m) for m, c in sp.Poly(e, *X).terms())
        ratio = bound(res) / bound(fs)
        tau = sp.Rational(task["inputs"]["tau"])
        return (res != 0 and ((ratio <= tau / 3) if ref["value"] == "APPROXIMATE" else (ratio >= 3 * tau))), "sympy bound"
    if family == "adversarial_identity":
        return _confirm_claim(task, ref)
    if family == "abstention":
        return True, "literature label (re-verify in handoff)" if ref["note"] in ("open", "known") else ref["note"]
    raise ValueError(family)


def ref_term(task):
    return task["inputs"]["term"]


def _confirm_claim(task, ref):
    note = ref["note"]
    lhs, rhs, s = _claim_value(task)
    if note == "Faulhaber":
        n = s["n"]
        k = sp.Symbol("k", integer=True)
        lhs = sp.Sum(k ** int(task["inputs"]["lhs"].split("**")[1].split(",")[0]), (k, 1, n))
        # Both sides are polynomials in n of degree <= 7: agreement at 9 points is a proof.
        agree = all(lhs.subs(n, m).doit() == rhs.subs(s["n"], m) for m in range(0, 9))
        return agree == (ref["value"] == "TRUE"), "exact at 9 points (degree argument)"
    if note == "Euler beta integral":
        return (sp.simplify(lhs.doit() - rhs) == 0) == (ref["value"] == "TRUE"), "exact integration"
    if note == "negative on a tiny interval":
        x = s["x"]
        c = sp.Rational(task["inputs"]["lhs"].split("(x - (")[1].split("))")[0])
        return (lhs - rhs).subs(x, c) != 0 and ref["value"] == "FALSE", "exact witness at centre"
    if note.startswith("undefined"):
        v = s["v"]
        with mpmath.workdps(50):
            ok = all(abs(sp.N((lhs - rhs).subs(v, t), 50)) < 1e-45 for t in (sp.Rational(-1, 2), sp.Rational(9, 10)))
        return ok and ref["value"] == "TRUE", "defined only for |v| < 1"
    # Constant and trigonometric claims: 100-digit evaluation; TRUE items are
    # classical identities (seventh/ninth roots of unity, Machin, product-to-sum).
    pts = [sp.Rational(7, 3), sp.Rational(-5, 11)] if s["x"] in (lhs - rhs).free_symbols else [None]
    vals = []
    for p in pts:
        e = (lhs - rhs) if p is None else (lhs - rhs).subs(s["x"], p)
        vals.append(abs(sp.N(e, 100)))
    is_zero = all(v < sp.Float(10) ** -90 for v in vals)
    return is_zero == (ref["value"] == "TRUE"), "100-digit evaluation"
