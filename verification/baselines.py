"""Two-valued verifiers representative of current tool-using agent practice.

Each returns True (claim accepted) or False (claim rejected). They model the
checks a frontier model typically writes when asked to "verify" an identity.
"""

import random
import zlib

import mpmath
import numpy as np
import sympy as sp

from verification.kernel import assumption_symbols


def _setup(claim):
    mapping = assumption_symbols(claim.domain)
    diff = sp.sympify(claim.difference()).xreplace(mapping)
    lhs = sp.sympify(claim.lhs).xreplace(mapping)
    domain = {mapping[s]: claim.domain[s] for s in claim.domain}
    seed = zlib.crc32(("baseline" + sp.srepr(diff)).encode())
    return diff, lhs, domain, random.Random(seed)


def simplify_zero(claim):
    """B1: accept iff sympy.simplify(lhs - rhs) == 0."""
    diff, *_ = _setup(claim)
    try:
        return sp.simplify(diff) == 0
    except Exception:
        return False


def _float_points(domain, rng, n):
    variables = list(domain)
    return [{v: float(domain[v][0]) + (float(domain[v][1]) - float(domain[v][0])) * rng.random()
             for v in variables} for _ in range(n)]


def float_check(claim, n=8, rtol=1e-9, atol=1e-9):
    """B2: accept iff numpy evaluation agrees at n random points (np.isclose)."""
    diff, lhs, domain, rng = _setup(claim)
    variables = list(domain)
    f = sp.lambdify(variables, diff, "numpy")
    g = sp.lambdify(variables, lhs, "numpy")
    agreed = 0
    for point in _float_points(domain, rng, n):
        args = [point[v] for v in variables]
        with np.errstate(all="ignore"):
            try:
                d, scale = complex(f(*args)), complex(g(*args))
            except (ZeroDivisionError, ValueError, OverflowError):
                continue
        if not (np.isfinite(d) and np.isfinite(scale)):
            continue  # skip undefined points, as typical scripts do
        if abs(d) > atol + rtol * abs(scale):
            return False
        agreed += 1
    return agreed > 0


def agent_check(claim):
    """B3: simplify first, numerical spot check as fallback."""
    return simplify_zero(claim) or float_check(claim)


def expert_check(claim, n=20, dps=30):
    """B4: simplify, else 30-digit mpmath at 20 points with tolerance 1e-20."""
    if simplify_zero(claim):
        return True
    diff, lhs, domain, rng = _setup(claim)
    variables = list(domain)
    f = sp.lambdify(variables, diff, "mpmath")
    g = sp.lambdify(variables, lhs, "mpmath")
    agreed = 0
    with mpmath.workdps(dps):
        for point in _float_points(domain, rng, n):
            args = [mpmath.mpf(point[v]) for v in variables]
            try:
                d, scale = f(*args), g(*args)
            except (ZeroDivisionError, ValueError):
                continue
            if not (mpmath.isfinite(d) and mpmath.isfinite(scale)):
                continue
            if abs(d) > mpmath.mpf(10) ** -20 * (1 + abs(scale)):
                return False
            agreed += 1
    return agreed > 0


def _strong_numeric(claim, points, dps=60, tol=1e-45):
    diff, lhs, domain, _ = _setup(claim)
    variables = list(domain)
    f = sp.lambdify(variables, diff, "mpmath")
    g = sp.lambdify(variables, lhs, "mpmath")
    agreed = 0
    with mpmath.workdps(dps):
        for point in points:
            args = [mpmath.mpf(sp.Rational(point[v]).p) / sp.Rational(point[v]).q for v in variables]
            try:
                d, scale = f(*args), g(*args)
            except (ZeroDivisionError, ValueError, TypeError):
                continue
            if not (mpmath.isfinite(d) and mpmath.isfinite(scale)):
                continue
            if abs(mpmath.im(d)) > 0 or abs(mpmath.im(scale)) > 0:
                continue  # outside the real domain of a side
            if abs(d) > tol * max(1, abs(scale)):
                return False
            agreed += 1
    return agreed > 0


def strong_numeric_check(claim, n=100):
    """B5: simplify, else 60 digits at 100 random and near-face points, tol 1e-45."""
    if simplify_zero(claim):
        return True
    _, _, domain, rng = _setup(claim)
    from verification.kernel import _rational_in
    points = [{v: _rational_in(*domain[v], rng.random()) for v in domain} for _ in range(n)]
    for v in domain:
        for u in (1e-3, 1 - 1e-3):
            p = {w: _rational_in(*domain[w], rng.random()) for w in domain}
            p[v] = _rational_in(*domain[v], u)
            points.append(p)
    return _strong_numeric(claim, points or [{}])


def guided_numeric_check(claim):
    """B6: B5 tolerance on the kernel's structure-guided points (no certificates)."""
    if simplify_zero(claim):
        return True
    from verification.kernel import candidate_points
    diff, _, domain, rng = _setup(claim)
    return _strong_numeric(claim, candidate_points(diff, domain, rng, 100))


BASELINES = {
    "B1_simplify": simplify_zero,
    "B2_float": float_check,
    "B3_agent": agent_check,
    "B4_expert": expert_check,
    "B5_strong_numeric": strong_numeric_check,
    "B6_guided_numeric": guided_numeric_check,
}
