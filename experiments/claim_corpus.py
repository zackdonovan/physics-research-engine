"""Deterministic labeled corpus of equational claims for verifier evaluation.

Each item is (family, label, Claim, witness). True items are produced from
valid rewrite rules under the stated domain. False items model error classes
that appear in AI-generated derivations: sign and factor slips, branch
errors, near-identities, failures confined to small regions, truncated
expansions presented as exact, numerically coincident constants, and
physics-specific conservation and curvature errors. Every false item carries a
generator-supplied witness point used only to confirm the label independently
of the verifiers (200-digit mpmath evaluation).

The family mix is a design choice, not an estimate of the error distribution
of any particular model; results are therefore reported per family.
"""

import random

import mpmath
import sympy as sp

from verification.kernel import Claim

x, y = sp.symbols("x y", real=True)
R = sp.Rational
REAL = {x: (-5, 5), y: (-5, 5)}
POS = {x: (R(1, 10), 5), y: (R(1, 10), 5)}


def _poly(rng, positive=False, degree=2):
    terms = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            if rng.random() < 0.45:
                c = rng.randint(1, 4) if positive else rng.choice([-3, -2, -1, 1, 2, 3])
                terms.append(c * x**i * y**j)
    if not terms or all(t.is_number for t in terms):
        terms.append((1 if positive else rng.choice([-1, 1])) * x)
    if positive:
        terms.append(rng.randint(1, 3))
    return sp.Add(*terms)


def _small(rng):
    """Small-coefficient linear argument for trigonometric atoms."""
    return rng.choice([1, 2, -1]) * x + rng.choice([0, 1, -1]) * y + R(rng.randint(-3, 3), 2)


def _point(rng, domain):
    return {v: sp.Rational(rng.randint(1, 999), 1000) * (hi - lo) + lo
            for v, (lo, hi) in ((v, tuple(map(sp.Rational, b))) for v, b in domain.items())}


def true_families(rng):
    u, v = _poly(rng), _poly(rng)
    p, q = _poly(rng, True), _poly(rng, True)
    a, b = _small(rng), _small(rng)
    k = rng.choice([2, 3])
    rat = _poly(rng, degree=1) / ((x - rng.randint(6, 9)) * (x + rng.randint(6, 9)))
    return {
        "t_poly_expand": (Claim((u + v) ** k, sp.expand((u + v) ** k), REAL)),
        "t_pythagorean": (Claim(u * (sp.sin(a) ** 2 + sp.cos(a) ** 2), u, REAL)),
        "t_multiangle": rng.choice([
            Claim(sp.sin(3 * a), 3 * sp.sin(a) - 4 * sp.sin(a) ** 3, REAL),
            Claim(sp.cos(a) ** 4 - sp.sin(a) ** 4, sp.cos(2 * a), REAL),
            Claim(sp.sin(a + b), sp.sin(a) * sp.cos(b) + sp.cos(a) * sp.sin(b), REAL),
        ]),
        "t_half_angle": Claim(sp.sin(a) / (1 + sp.cos(a)), (1 - sp.cos(a)) / sp.sin(a), REAL),
        "t_exponential": Claim(sp.exp(a) ** k * sp.exp(-b / 2), sp.exp(k * a - b / 2), REAL),
        "t_root_positive": Claim(sp.sqrt(p**2 * q), p * sp.sqrt(q), POS),
        "t_log_positive": Claim(sp.log(p * q**2), sp.log(p) + 2 * sp.log(q), POS),
        "t_partial_fraction": Claim(sp.apart(rat, x), rat, REAL),
        "t_atan_positive": Claim(sp.atan(p) + sp.atan(1 / p), sp.pi / 2, POS),
        "t_radical_conjugate": Claim((sp.sqrt(p) + sp.sqrt(q)) * (sp.sqrt(p) - sp.sqrt(q)), p - q, POS),
    }


def false_families(rng):
    u, v = _poly(rng), _poly(rng)
    p = _poly(rng, True)
    a = _small(rng)
    k = rng.choice([2, 3])
    expanded = sp.expand((u + v) ** k)
    term = rng.choice(expanded.args)
    centre = R(rng.randint(-4000, 4000), rng.choice([997, 1009, 1013]))
    width = rng.choice([R(1, 100), R(1, 1000), R(1, 10**5)])
    g = (x - centre) ** 2 - width**2
    h = rng.choice([R(1, 20), R(1, 10)])
    small = {x: (-h, h), y: (-h, h)}
    lin = rng.choice([1, 2]) * x + rng.choice([0, 1]) * y
    perturb = rng.choice([R(1, 10**8), R(1, 10**12), R(1, 10**15)])
    shift = R(rng.randint(30, 49), 10)
    items = {
        "f_sign_slip": (Claim((u + v) ** k, expanded - 2 * term, REAL), None),
        "f_factor_slip": (Claim(sp.sin(2 * a), sp.sin(a) * sp.cos(a), REAL), None),
        "f_branch_sqrt": (Claim(sp.sqrt((x - centre) ** 2 * (y**2 + 1)),
                                (x - centre) * sp.sqrt(y**2 + 1), REAL),
                          {x: centre - 1, y: R(1, 2)}),
        "f_branch_atan": (Claim(sp.atan(x - shift) + sp.atan(1 / (x - shift)), sp.pi / 2,
                                {x: (-5, 5)}), {x: R(0)}),
        "f_branch_asin": (Claim(sp.asin(sp.sin(x + y)), x + y, REAL), {x: R(3), y: R(1)}),
        "f_near_coefficient": (Claim(u * sp.cos(a) ** 2, u * (1 + perturb) - u * sp.sin(a) ** 2, REAL), None),
        "f_regional_abs": (Claim(sp.Abs(g) * (1 + y**2), g * (1 + y**2), REAL), {x: centre, y: R(0)}),
        "f_truncated_series": (rng.choice([
            Claim(sp.sin(lin), lin - lin**3 / 6 + lin**5 / 120, small),
            Claim(sp.exp(lin), 1 + lin + lin**2 / 2 + lin**3 / 6 + lin**4 / 24, small),
            Claim(sp.sqrt(1 + lin**2), 1 + lin**2 / 2 - lin**4 / 8, small),
        ]), {x: h / 2, y: h / 3}),
    }
    return items


def constant_claims():
    """Near-coincidences among constants (all false) and true closed forms."""
    out = []
    pi_conv = [R(22, 7), R(333, 106), R(355, 113), R(103993, 33102), R(104348, 33215)]
    for c in pi_conv:
        out.append(("f_constant_coincidence", False, Claim(sp.pi, c, {}), {}))
    out.append(("f_constant_coincidence", False,
                Claim(sp.exp(sp.pi * sp.sqrt(163)), 640320**3 + 744, {}), {}))
    out.append(("f_constant_coincidence", False,
                Claim(sp.exp(sp.pi) - sp.pi, R(19999099979, 10**9), {}), {}))
    out.append(("f_constant_coincidence", False, Claim(sp.sqrt(2), R(665857, 470832), {}), {}))
    out.append(("t_constant_closed_form", True,
                Claim(sp.sqrt(2 + sp.sqrt(3)), (sp.sqrt(6) + sp.sqrt(2)) / 2, {}), None))
    out.append(("t_constant_closed_form", True,
                Claim(sp.cos(sp.pi / 5), (1 + sp.sqrt(5)) / 4, {}), None))
    out.append(("t_constant_closed_form", True,
                Claim(sp.sin(sp.pi / 12), (sp.sqrt(6) - sp.sqrt(2)) / 4, {}), None))
    out.append(("t_constant_closed_form", True,
                Claim((2 + sp.sqrt(3)) ** R(1, 2) - (2 - sp.sqrt(3)) ** R(1, 2), sp.sqrt(2), {}), None))
    return out


def physics_claims():
    """Conservation, curvature and kinematics claims with known status."""
    from experiments.benchmarks import kepler
    from experiments.integral_discovery import henon_heiles, X, Y, PX, PY
    from physics.relativity import Geometry

    out = []
    orbit, angular, (ax, ay) = kepler()
    q1, q2 = orbit.q
    pq1, pq2 = orbit.p
    box = {q1: (R(1, 2), 2), q2: (R(1, 2), 2), pq1: (-1, 1), pq2: (-1, 1)}

    def conserved(system, f):
        return sum(sp.diff(f, q) * sp.diff(system.energy, p) - sp.diff(f, p) * sp.diff(system.energy, q)
                   for q, p in zip(system.q, system.p))

    r = sp.sqrt(q1**2 + q2**2)
    out.append(("t_physics_conservation", True, Claim(conserved(orbit, angular), 0, box), None))
    out.append(("t_physics_conservation", True, Claim(conserved(orbit, ax), 0, box), None))
    out.append(("f_physics_conservation", False,
                Claim(conserved(orbit, pq2 * angular + q1 / r), 0, box), {q1: 1, q2: 1, pq1: R(1, 2), pq2: R(1, 3)}))
    out.append(("f_physics_conservation", False,
                Claim(conserved(orbit, pq2 * angular - q1 / r**2), 0, box), {q1: 1, q2: 1, pq1: R(1, 2), pq2: R(1, 3)}))
    hh = henon_heiles(-1)
    hbox = {v: (-R(1, 100), R(1, 100)) for v in (X, Y, PX, PY)}
    out.append(("f_physics_conservation", False,
                Claim(conserved(hh, (PX**2 + X**2) / 2), 0, hbox), {X: R(1, 200), Y: R(1, 300), PX: R(1, 250), PY: R(1, 170)}))
    sep = henon_heiles(1)
    u, pu = X + Y, PX + PY
    integral = (pu**2 + u**2) / 4 + u**3 / 6
    out.append(("t_physics_conservation", True, Claim(conserved(sep, integral), 0, hbox), None))
    out.append(("f_physics_conservation", False,
                Claim(conserved(sep, (pu**2 + u**2) / 4 + u**3 / 3), 0, hbox),
                {X: R(1, 200), Y: R(1, 300), PX: R(1, 250), PY: R(1, 170)}))

    # Curvature: 2-sphere of radius a, and Schwarzschild Kretschmann.
    th, ph = sp.symbols("theta phi", real=True)
    a_ = sp.Symbol("a", positive=True)
    sphere = Geometry((th, ph), sp.diag(a_**2, a_**2 * sp.sin(th) ** 2))
    cbox = {th: (R(1, 4), 3), a_: (R(1, 2), 3)}
    out.append(("t_physics_curvature", True, Claim(sphere.scalar, 2 / a_**2, cbox), None))
    out.append(("f_physics_curvature", False, Claim(sphere.scalar, -2 / a_**2, cbox), {th: 1, a_: 1}))
    out.append(("f_physics_curvature", False, Claim(sphere.kretschmann, 2 / a_**4, cbox), {th: 1, a_: 1}))
    t, rr, th2, ph2 = sp.symbols("t r theta phi", real=True)
    M = sp.Symbol("M", positive=True)
    f = 1 - 2 * M / rr
    schw = Geometry((t, rr, th2, ph2), sp.diag(-f, 1 / f, rr**2, rr**2 * sp.sin(th2) ** 2))
    sbox = {rr: (3, 20), M: (R(1, 2), 1), th2: (R(1, 4), 3)}
    out.append(("t_physics_curvature", True, Claim(schw.kretschmann, 48 * M**2 / rr**6, sbox), None))
    out.append(("f_physics_curvature", False, Claim(schw.kretschmann, 12 * M**2 / rr**6, sbox), {rr: 4, M: 1, th2: 1}))
    out.append(("t_physics_curvature", True, Claim(schw.christoffel[1, 0, 0], M * (rr - 2 * M) / rr**3, sbox), None))
    out.append(("f_physics_curvature", False, Claim(schw.christoffel[1, 0, 0], M / rr**2, sbox), {rr: 4, M: 1, th2: 1}))

    # Special-relativistic kinematics, c = 1, v in (0, 1).
    v_, m_ = sp.symbols("v m", positive=True)
    gamma = 1 / sp.sqrt(1 - v_**2)
    kbox = {v_: (R(1, 100), R(99, 100)), m_: (R(1, 2), 2)}
    out.append(("t_physics_kinematics", True,
                Claim((gamma * m_) ** 2 - (gamma * m_ * v_) ** 2, m_**2, kbox), None))
    out.append(("t_physics_kinematics", True,
                Claim(gamma * m_ - m_, m_ * v_**2 * gamma**2 / (gamma + 1) * (1 / gamma) * gamma, kbox), None))
    slow = {v_: (-R(1, 1000), R(1, 1000)), m_: (R(1, 2), 2)}
    out.append(("f_physics_kinematics", False,
                Claim(gamma * m_ - m_, m_ * v_**2 / 2 + 3 * m_ * v_**4 / 8, slow), {v_: R(1, 2000), m_: 1}))
    return out


def corpus(n_per_family=20, seed=20261130):
    rng = random.Random(seed)
    items = []
    for _ in range(n_per_family):
        for fam, claim in true_families(rng).items():
            claim.name = fam
            items.append((fam, True, claim, None))
        for fam, (claim, witness) in false_families(rng).items():
            claim.name = fam
            items.append((fam, False, claim, witness))
    items.extend(constant_claims())
    items.extend(physics_claims())
    return items


def confirm_label(label, claim, witness, rng, dps=200):
    """Independent ground-truth check at 200 digits. Returns (ok, detail)."""
    diff = claim.difference()
    variables = list(claim.domain)
    f = sp.lambdify(variables, diff, "mpmath")
    with mpmath.workdps(dps):
        if label:
            worst = mpmath.mpf(0)
            for _ in range(3):
                pt = _point(rng, claim.domain)
                val = f(*[mpmath.mpf(pt[v].p) / pt[v].q for v in variables])
                worst = max(worst, abs(val))
            return worst < mpmath.mpf(10) ** (-150), float(worst)
        points = [witness] if witness else []
        points += [_point(rng, claim.domain) for _ in range(5)]
        for pt in points:
            if pt is None:
                continue
            try:
                val = f(*[mpmath.mpf(sp.Rational(pt[v]).p) / sp.Rational(pt[v]).q for v in variables])
            except (ValueError, ZeroDivisionError):
                continue
            if abs(mpmath.im(val)) < mpmath.mpf(10) ** -150 and abs(val) > mpmath.mpf(10) ** (-100):
                return True, float(abs(val))
        return False, None
