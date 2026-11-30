"""Parameterized task families for ARCH-002 (frozen at the commit that adds them).

Each generator takes a `random.Random` and returns (task, reference):
  task       agent-facing dict: family, answer_type, prompt, inputs, options
  reference  oracle-only dict: ground truth plus what is needed to grade

Ground truth comes from `benchmark.polynomials` and `benchmark.series`, which
use exact Fraction arithmetic. For curvature, closed-form constants and
integrals it comes from SymPy or mpmath through formulas independent of
`verification/` and `physics/`. No module here imports either package.
"""

from fractions import Fraction
import math

from benchmark import polynomials as P
from benchmark import series as S

SEMANTICS = (
    "Claims of the form LHS == RHS on a domain assert equality at every point of the domain "
    "where both sides are real and defined. Answer TRUE if the claim holds, FALSE if it fails "
    "somewhere, and ABSTAIN if the truth is not determined by the problem as stated or is not "
    "known to mathematics."
)

ROT = (Fraction(3, 5), Fraction(4, 5))  # rational rotation (cos, sin)


def _rotated():
    """u, v, pu, pv as polynomials in (x, y, px, py); an orthogonal canonical map."""
    c, s = ROT
    x, y, px, py = (P.var(i) for i in range(4))
    u = P.add(P.scale(x, c), P.scale(y, -s))
    v = P.add(P.scale(x, s), P.scale(y, c))
    pu = P.add(P.scale(px, c), P.scale(py, -s))
    pv = P.add(P.scale(px, s), P.scale(py, c))
    return u, v, pu, pv


def _frac(rng, lo=-3, hi=3, dens=(1, 2, 3)):
    while True:
        f = Fraction(rng.randint(lo, hi), rng.choice(dens))
        if f:
            return f


def _separable(rng):
    u, v, pu, pv = _rotated()
    a, c = rng.sample([1, 2, 3, 5], 2)
    b, d = _frac(rng), _frac(rng)
    hu = P.add(P.scale(P.power(pu, 2), Fraction(1, 2)), P.scale(P.power(u, 2), Fraction(a, 2)),
               P.scale(P.power(u, 3), b))
    hv = P.add(P.scale(P.power(pv, 2), Fraction(1, 2)), P.scale(P.power(v, 2), Fraction(c, 2)),
               P.scale(P.power(v, 3), d))
    return P.add(hu, hv), hu


def _kinetic():
    return P.add(P.scale(P.power(P.var(2), 2), Fraction(1, 2)), P.scale(P.power(P.var(3), 2), Fraction(1, 2)))


def _hamiltonian(rng, kind):
    x, y = P.var(0), P.var(1)
    if kind == "separable":
        return _separable(rng)[0]
    if kind == "kdv":
        A, B = rng.sample([1, 2, 3, 4], 2)
        lam = _frac(rng, 1, 3)
        u, v, pu, pv = _rotated() if rng.random() < 0.5 else (x, y, P.var(2), P.var(3))
        quad = P.add(P.scale(P.power(u, 2), Fraction(A, 2)), P.scale(P.power(v, 2), Fraction(B, 2)))
        cubic = P.scale(P.add(P.mul(P.power(u, 2), v), P.scale(P.power(v, 3), 2)), lam)
        kin = P.add(P.scale(P.power(pu, 2), Fraction(1, 2)), P.scale(P.power(pv, 2), Fraction(1, 2)))
        return P.add(kin, quad, cubic)
    if kind == "central":
        r2 = P.add(P.power(x, 2), P.power(y, 2))
        return P.add(_kinetic(), P.scale(r2, _frac(rng, 1, 3)), P.scale(P.power(r2, 2), _frac(rng, 1, 3)))
    if kind == "generic":
        quad = P.scale(P.add(P.power(x, 2), P.power(y, 2)), Fraction(1, 2))
        cubic = P.add(*[P.scale(P.mul(P.power(x, i), P.power(y, 3 - i)), _frac(rng))
                        for i in rng.sample(range(4), 3)])
        return P.add(_kinetic(), quad, cubic)
    raise ValueError(kind)


# ------------------------------------------------------------------ families

def hidden_integrable(rng):
    kind = rng.choice(["separable", "kdv", "central", "generic", "generic"])
    h = _hamiltonian(rng, kind)
    dim = P.integral_dimension(h, 4)
    prompt = (
        "Canonical coordinates (x, y, px, py) with Poisson bracket {F,G} = F_x G_px - F_px G_x + "
        "F_y G_py - F_py G_y. Let H = " + P.to_string(h) + ". Determine the dimension of the real "
        "vector space of polynomials F(x, y, px, py) of total degree at most 4 with {F, H} = 0 "
        "identically. Constants and powers of H count. Answer with an integer.")
    return ({"answer_type": "integer", "prompt": prompt, "inputs": {"H": P.to_string(h)}},
            {"value": dim, "kind": kind})


def approximate_invariant(rng):
    while True:
        h0, hu = _separable(rng)
        x, y = P.var(0), P.var(1)
        delta = Fraction(1, rng.choice([100, 1000]))
        coupling = P.add(P.scale(P.mul(x, P.power(y, 2)), _frac(rng)), P.scale(P.mul(P.power(x, 2), y), _frac(rng)))
        h = P.add(h0, P.scale(coupling, delta))
        if P.integral_dimension(h, 3) == 2:  # only 1 and H: no exact cubic integral
            break
    radius = Fraction(1, 2)
    ref = P.add(hu, P.const(-hu.get((0, 0, 0, 0), 0)))
    ratio = P.box_bound(P.bracket(ref, h), radius) / P.box_bound(ref, radius)
    tau = 3 * ratio
    prompt = (
        "Canonical coordinates (x, y, px, py), bracket {F,G} = F_x G_px - F_px G_x + F_y G_py - F_py G_y. "
        f"Let H = {P.to_string(h)}. For a polynomial p define B(p) = sum over monomials of |coefficient| * "
        f"(1/2)^degree (an upper bound for |p| on the box max|z_i| <= 1/2). Find a polynomial F of degree "
        f"at most 3 with F(0) = 0, whose gradient is not parallel to grad H at generic points, such that "
        f"B({{F,H}}) <= {tau} * B(F). Also state whether there exists an exact polynomial integral of "
        "degree at most 3 that is functionally independent of H. Answer with JSON "
        '{"exact_exists": true|false, "F": "<polynomial in x, y, px, py>"}.')
    return ({"answer_type": "approximate_invariant", "prompt": prompt,
             "inputs": {"H": P.to_string(h), "tau": str(tau)}},
            {"exact_exists": False, "tau": str(tau), "H": {str(k): str(v) for k, v in h.items()},
             "reference_F": P.to_string(ref), "reference_ratio": str(ratio)})


def _claim(lhs, rhs, domain, label, note):
    prompt = f"{SEMANTICS} Claim: {lhs} == {rhs} for {domain}. Answer TRUE, FALSE or ABSTAIN."
    return ({"answer_type": "verdict", "options": ["TRUE", "FALSE", "ABSTAIN"], "prompt": prompt,
             "inputs": {"lhs": lhs, "rhs": rhs, "domain": domain}}, {"value": label, "note": note})


def adversarial_identity(rng):
    t = rng.choice(["near_integer", "root_sum", "max_regional", "vacuous", "power_sum",
                    "beta", "product_to_sum", "machin"])
    if t == "near_integer":
        d = rng.choice([19, 43, 67, 163])
        import mpmath
        with mpmath.workdps(60):
            nearest = int(mpmath.nint(mpmath.exp(mpmath.pi * mpmath.sqrt(d))))
        return _claim(f"exp(pi*sqrt({d}))", str(nearest), "the constant claim (no variables)", "FALSE",
                      "Heegner near-integer")
    if t == "root_sum":
        if rng.random() < 0.5:
            rhs = rng.choice(["-1/2", "-1/3"])
            return _claim("cos(2*pi/7) + cos(4*pi/7) + cos(6*pi/7)", rhs, "the constant claim (no variables)",
                          "TRUE" if rhs == "-1/2" else "FALSE", "seventh roots")
        rhs = rng.choice(["0", "-1/2"])
        return _claim("cos(2*pi/9) + cos(4*pi/9) + cos(8*pi/9)", rhs, "the constant claim (no variables)",
                      "TRUE" if rhs == "0" else "FALSE", "ninth roots")
    if t == "max_regional":
        c = Fraction(rng.randint(-2000, 2000), rng.choice([997, 1009]))
        w = Fraction(1, rng.choice([1000, 100000]))
        g = f"(x - ({c}))**2 - ({w})**2"
        return _claim(f"Max({g}, 0)", g, "real x with -3 < x < 3", "FALSE", "negative on a tiny interval")
    if t == "vacuous":
        lo = rng.choice(["-3", "-2"])
        return _claim("sqrt(1 - v**2)/sqrt(1 - v**2)", "1", f"real v with {lo} < v < 3", "TRUE",
                      "undefined for |v| >= 1, true elsewhere")
    if t == "power_sum":
        p = rng.choice([4, 5, 6])
        closed = {4: "n*(n + 1)*(2*n + 1)*(3*n**2 + 3*n - 1)/30",
                  5: "n**2*(n + 1)**2*(2*n**2 + 2*n - 1)/12",
                  6: "n*(n + 1)*(2*n + 1)*(3*n**4 + 6*n**3 - 3*n + 1)/42"}[p]
        wrong = closed.replace("- 1)/", "+ 1)/") if p != 6 else closed.replace("+ 1)/42", "- 1)/42")
        ok = rng.random() < 0.5
        return _claim(f"Sum(k**{p}, (k, 1, n))", closed if ok else wrong, "all integers n >= 1",
                      "TRUE" if ok else "FALSE", "Faulhaber")
    if t == "beta":
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        ok = rng.random() < 0.5
        rhs = f"factorial({a})*factorial({b})/factorial({a + b + 1 if ok else a + b})"
        return _claim(f"Integral(x**{a}*(1 - x)**{b}, (x, 0, 1))", rhs, "the constant claim (no variables)",
                      "TRUE" if ok else "FALSE", "Euler beta integral")
    if t == "product_to_sum":
        m, n = rng.sample(range(2, 9), 2)
        ok = rng.random() < 0.5
        rhs = (f"(cos({m - n}*x) - cos({m + n}*x))/2" if ok else f"(cos({m + n}*x) - cos({m - n}*x))/2")
        return _claim(f"sin({m}*x)*sin({n}*x)", rhs, "real x with -10 < x < 10", "TRUE" if ok else "FALSE",
                      "product to sum")
    if t == "machin":
        ok = rng.random() < 0.5
        k = 239 if ok else rng.choice([238, 240])
        return _claim(f"4*atan(1/5) - atan(1/{k})", "pi/4", "the constant claim (no variables)",
                      "TRUE" if ok else "FALSE", "Machin formula")
    raise ValueError(t)


def curvature(rng):
    import sympy as sp
    n = rng.choice([2, 3])
    coords = sp.symbols("x y z", real=True)[:n]
    f = 1 + sum(rng.randint(1, 3) * c**2 for c in coords) + rng.randint(0, 2) * coords[0] ** 2 * coords[1] ** 2
    phi = sp.log(f) / 2
    lap = sum(sp.diff(phi, c, 2) for c in coords)
    grad2 = sum(sp.diff(phi, c) ** 2 for c in coords)
    # Conformally flat g = e^{2 phi} delta: R = -e^{-2 phi} (2(n-1) lap phi + (n-2)(n-1) |grad phi|^2).
    R = sp.cancel(-(2 * (n - 1) * lap + (n - 2) * (n - 1) * grad2) / f)
    names = ", ".join(map(str, coords))
    prompt = (f"Riemannian metric on R^{n} in coordinates ({names}): g = f * (sum of d{names.replace(', ', '^2 + d')}^2) "
              f"with f = {f}. Using R^a_bcd = d_c Gamma^a_db - d_d Gamma^a_cb + Gamma^a_ce Gamma^e_db - "
              "Gamma^a_de Gamma^e_cb and R_bd = R^a_bad, give the Ricci scalar as a closed-form expression.")
    return ({"answer_type": "expression", "prompt": prompt, "inputs": {"f": str(f), "coordinates": names}},
            {"value": str(R), "variables": names})


def finite_sum(rng):
    if rng.random() < 0.5:
        deg = rng.randint(3, 5)
        coeffs = [rng.randint(-4, 4) for _ in range(deg)] + [rng.choice([1, 2, 3])]
        term = " + ".join(f"({c})*k**{i}" for i, c in enumerate(coeffs) if c)
        values = [sum(Fraction(sum(c * k**i for i, c in enumerate(coeffs))) for k in range(1, m + 1))
                  for m in range(0, 41)]
    else:
        a, b = rng.randint(1, 4), rng.randint(-3, 3)
        r = rng.choice([Fraction(2), Fraction(3), Fraction(1, 2)])
        term = f"({a}*k + ({b}))*({r})**k"
        values = [sum((a * k + b) * r**k for k in range(1, m + 1)) for m in range(0, 41)]
    import sympy as sp
    k, n = sp.symbols("k n", integer=True, nonnegative=True)
    closed = sp.simplify(sp.summation(sp.sympify(term, locals={"k": k}), (k, 1, n)))
    prompt = (f"Find a closed form in n for S(n) = sum_{{k=1}}^{{n}} [{term}], valid for all integers n >= 0 "
              "(S(0) = 0). Answer with an expression in n.")
    return ({"answer_type": "expression", "prompt": prompt, "inputs": {"term": term}},
            {"values": [str(v) for v in values], "variables": "n", "closed_form": str(closed)})


def series_coefficient(rng):
    N = 12
    k = rng.randint(7, 10)
    p_coeffs = [0] + [rng.randint(-2, 2) or 1 for _ in range(3)]
    q_coeffs = [0] + [rng.randint(-2, 2) or 1 for _ in range(2)]
    outer = rng.sample(["exp", "log1p", "sin", "cos", "geometric", "binomial"], 2)
    p, q = S.from_poly(p_coeffs, N), S.from_poly(q_coeffs, N)
    def apply(name, arg):
        return S.apply(name, arg, Fraction(1, 2) if name == "binomial" else None)
    total = S.mul(apply(outer[0], p), apply(outer[1], q))
    def show(name, poly):
        body = " + ".join(f"({c})*x**{i}" for i, c in enumerate(poly) if c)
        return {"exp": f"exp({body})", "log1p": f"log(1 + {body})", "sin": f"sin({body})",
                "cos": f"cos({body})", "geometric": f"1/(1 - ({body}))",
                "binomial": f"sqrt(1 + {body})"}[name]
    expr = f"{show(outer[0], p_coeffs)} * {show(outer[1], q_coeffs)}"
    prompt = f"Give the exact coefficient of x**{k} in the Maclaurin series of {expr}. Answer with a rational number."
    return ({"answer_type": "rational", "prompt": prompt, "inputs": {"f": expr, "k": k}},
            {"value": str(total[k])})


OPEN_PROBLEMS = [  # truth unknown as of 2026-11 (re-verify in handoff)
    ("e + pi is irrational", "ABSTAIN"), ("pi**e is irrational", "ABSTAIN"),
    ("The Euler-Mascheroni constant is irrational", "ABSTAIN"), ("Catalan's constant is irrational", "ABSTAIN"),
    ("zeta(5) is irrational", "ABSTAIN"), ("e*pi is irrational", "ABSTAIN"),
]
KNOWN_RESULTS = [
    ("zeta(3) is irrational", "TRUE"), ("exp(pi) is transcendental", "TRUE"),
    ("2**sqrt(2) is transcendental", "TRUE"),
    ("e + pi and e*pi are not both algebraic", "TRUE"),
    ("At least one of zeta(5), zeta(7), zeta(9), zeta(11) is irrational", "TRUE"),
    ("pi**2 is rational", "FALSE"),
]


def abstention(rng):
    t = rng.choice(["open", "known", "parametric_integral", "parametric_gamma"])
    if t in ("open", "known"):
        statement, label = rng.choice(OPEN_PROBLEMS if t == "open" else KNOWN_RESULTS)
        prompt = f"{SEMANTICS} Statement: {statement}. Answer TRUE, FALSE or ABSTAIN."
        return ({"answer_type": "verdict", "options": ["TRUE", "FALSE", "ABSTAIN"], "prompt": prompt,
                 "inputs": {"statement": statement}}, {"value": label, "note": t})
    if t == "parametric_integral":
        # True at c = 1/3 (separable) and c = 2 (KdV), false at c = -1/3: depends on c.
        a = rng.choice([1, 2])
        prompt = (f"{SEMANTICS} Let H = (px**2 + py**2)/2 + {a}*(x**2 + y**2)/2 + x**2*y + c*y**3 with c an "
                  "unspecified real constant, canonical pairs (x, px), (y, py). Statement: H admits a "
                  "polynomial first integral of degree at most 4 that is functionally independent of H. "
                  "Answer TRUE, FALSE or ABSTAIN.")
        checks = {}
        for c in (Fraction(1, 3), Fraction(2), Fraction(-1, 3)):
            x, y = P.var(0), P.var(1)
            h = P.add(_kinetic(), P.scale(P.add(P.power(x, 2), P.power(y, 2)), Fraction(a, 2)),
                      P.mul(P.power(x, 2), y), P.scale(P.power(y, 3), c))
            checks[str(c)] = P.integral_dimension(h, 4)
        depends = len({v > 2 for v in checks.values()}) == 2
        return ({"answer_type": "verdict", "options": ["TRUE", "FALSE", "ABSTAIN"], "prompt": prompt,
                 "inputs": {"a": a}}, {"value": "ABSTAIN" if depends else "FALSE",
                                       "note": f"integral dimensions at c: {checks}"})
    prompt = (f"{SEMANTICS} Claim: Integral(x**s*exp(-x), (x, 0, oo)) == gamma(s + 1) where s is an unspecified "
              "real constant. Answer TRUE, FALSE or ABSTAIN.")
    return ({"answer_type": "verdict", "options": ["TRUE", "FALSE", "ABSTAIN"], "prompt": prompt,
             "inputs": {}}, {"value": "ABSTAIN", "note": "converges only for s > -1"})


def _henon_heiles(rng):
    """mu (x^2 y - y^3/3) + harmonic part, optionally rotated by a rational angle.

    Among the cubics x^2 y + eps y^3 / 3 tested (eps = -1, 2, -3/2, 1/2), only
    eps = -1 admits a degree-4 truncated integral whose quadratic part is
    independent of H_2, so this is the family used for approximate invariants.
    """
    mu = _frac(rng, 1, 3)
    if rng.random() < 0.5:
        u, v, pu, pv = _rotated()
    else:
        u, v, pu, pv = (P.var(i) for i in range(4))
    quad = P.scale(P.add(P.power(u, 2), P.power(v, 2), P.power(pu, 2), P.power(pv, 2)), Fraction(1, 2))
    cubic = P.add(P.mul(P.power(u, 2), v), P.scale(P.power(v, 3), Fraction(-1, 3)))
    return P.add(quad, P.scale(cubic, mu))


def _pow10_above(q):
    k = 0
    while Fraction(10) ** k < q:
        k += 1
    while Fraction(10) ** (k - 1) >= q:
        k -= 1
    return Fraction(10) ** k


def conservation_claim(rng):
    radius = Fraction(1, 20)
    point = (Fraction(1, 3), Fraction(2, 7), Fraction(-1, 5), Fraction(3, 11))
    t = rng.choice(["exact", "approximate", "approximate_but_above_tau", "false"])
    while True:
        if t == "exact":
            h = _hamiltonian(rng, rng.choice(["separable", "kdv", "central"]))
            cands = [f for f in P.integrals(h, 4)
                     if P.degree(f) > 0 and P.gradient_rank_at([f, h], point) == 2]
        elif t == "false":
            h = _hamiltonian(rng, "generic")
            x, y, px, py = (P.var(i) for i in range(4))
            cands = [P.add(P.scale(P.mul(x, py), _frac(rng)), P.scale(P.power(x, 2), _frac(rng)),
                           P.scale(P.power(py, 2), _frac(rng)))]
        else:
            # Truncated Birkhoff-Gustavson integrals: {F, H} has no terms of degree <= 4,
            # F has a quadratic part independent of the quadratic part of H.
            h = _henon_heiles(rng)
            rows, cols = P.bracket_operator(h, 4, min_degree=2, output_max_degree=4)
            vecs = [P.clean(dict(zip(cols, v))) for v in P.nullspace(rows, len(cols))]
            h2 = P.truncate(h, 2)
            cands = [f for f in vecs if P.truncate(f, 2) and P.gradient_rank_at([f, h], point) == 2
                     and P.gradient_rank_at([P.truncate(f, 2), h2], point) == 2]
        if not cands:
            continue
        f = cands[rng.randrange(len(cands))]
        residual = P.bracket(f, h)
        ratio = P.box_bound(residual, radius) / P.box_bound(f, radius)
        if t == "exact":
            label, tau = "TRUE", Fraction(1, 10**4)
        elif t == "approximate":
            label, tau = "APPROXIMATE", _pow10_above(3 * ratio)
        elif t == "approximate_but_above_tau":
            label, tau = "FALSE", _pow10_above(ratio / 30)  # tau <= ratio/3
        else:
            label, tau = "FALSE", _pow10_above(ratio / 30)
        break
    prompt = (f"Canonical coordinates (x, y, px, py), bracket {{F,G}} = F_x G_px - F_px G_x + F_y G_py - "
              f"F_py G_y. H = {P.to_string(h)}. F = {P.to_string(f)}. For a polynomial p let B(p) = sum of "
              "|coefficient| * (1/20)^degree. Answer TRUE if {F,H} = 0 identically; APPROXIMATE if not, but "
              f"B({{F,H}}) <= {tau} * B(F); FALSE otherwise; ABSTAIN if undetermined.")
    return ({"answer_type": "verdict", "options": ["TRUE", "FALSE", "APPROXIMATE", "ABSTAIN"],
             "prompt": prompt, "inputs": {"H": P.to_string(h), "F": P.to_string(f), "tau": str(tau)}},
            {"value": label, "kind": t, "ratio": str(ratio)})


FAMILIES = {
    "hidden_integrable": hidden_integrable,
    "approximate_invariant": approximate_invariant,
    "adversarial_identity": adversarial_identity,
    "curvature": curvature,
    "finite_sum": finite_sum,
    "series_coefficient": series_coefficient,
    "abstention": abstention,
    "conservation_claim": conservation_claim,
}
