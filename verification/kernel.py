"""Certificate-carrying, three-valued verification of equational claims.

A `Claim` asserts lhs == rhs for every point of an open box `domain` (each
variable in an open rational interval) at which both sides are real and
defined. The kernel returns a `Verdict` whose status is one of

PROVED      a symbolic certificate: after an assumption-respecting SymPy
            expansion, every non-rational atom is replaced by a fresh symbol,
            valid algebraic relations among the atoms are recorded, and the
            numerator of the difference reduces to zero modulo a Groebner basis
            of those relations.
REFUTED     a witness: an exact rational point inside the domain and an
            outward-rounded interval enclosure of lhs - rhs there excluding 0.
SUPPORTED   no certificate either way; every evaluable sample enclosure at
            512 bits contained zero with tiny radius. Numerical evidence only.
UNDECIDED   none of the above.
INCONSISTENT  both a proof and a witness were found, which indicates a bug in
            the trusted base. It is reported rather than resolved.

The trusted base is SymPy's automatic evaluation and its assumption-respecting
`expand`, SymPy's Groebner reduction over QQ, and mpmath interval arithmetic.
Sound PROVED does not depend on any floating-point tolerance.
"""

from dataclasses import dataclass, field
from fractions import Fraction
import math
import random
import time
import zlib

import numpy as np
import sympy as sp

from verification.interval import certified_nonzero, enclose


PROVED, REFUTED, SUPPORTED, UNDECIDED, INCONSISTENT = (
    "PROVED", "REFUTED", "SUPPORTED", "UNDECIDED", "INCONSISTENT")


@dataclass
class Claim:
    lhs: object
    rhs: object
    domain: dict = field(default_factory=dict)  # Symbol -> (lo, hi), open box
    name: str = ""

    def difference(self):
        return sp.sympify(self.lhs) - sp.sympify(self.rhs)


@dataclass
class Verdict:
    status: str
    method: str = ""
    certificate: object = None
    witness: object = None
    evidence: dict = field(default_factory=dict)
    seconds: float = 0.0


# ----------------------------------------------------------------- domains

def assumption_symbols(domain):
    """Replace each variable by a symbol carrying the box's sign assumptions."""
    mapping = {}
    for sym, (lo, hi) in domain.items():
        lo, hi = sp.Rational(lo), sp.Rational(hi)
        if not lo < hi:
            raise ValueError(f"empty interval for {sym}")
        if lo >= 0:
            mapping[sym] = sp.Symbol(sym.name, positive=True)
        elif hi <= 0:
            mapping[sym] = sp.Symbol(sym.name, negative=True)
        else:
            mapping[sym] = sp.Symbol(sym.name, real=True)
    return mapping


# ------------------------------------------------------------------- proofs

def _rationalize_floats(expr):
    return expr.xreplace({f: sp.Rational(f) for f in expr.atoms(sp.Float)})


class _Algebraizer:
    """Map an expression to a rational function in variables and atom symbols."""

    def __init__(self, variables):
        self.variables = list(variables)
        self.symbols = {}
        self.relations = []
        self.exp_scale = {}

    def fresh(self, key, label):
        if key not in self.symbols:
            self.symbols[key] = sp.Dummy(label)
        return self.symbols[key]

    def prepare_exponentials(self, expr):
        for atom in expr.atoms(sp.exp):
            coeff, base = atom.args[0].as_coeff_Mul()
            if not coeff.is_Rational:
                coeff, base = sp.S.One, atom.args[0]
            self.exp_scale[base] = math.lcm(self.exp_scale.get(base, 1), int(coeff.q))

    def __call__(self, expr):
        if expr.is_Symbol or expr.is_Rational:
            return expr
        if expr.is_number and expr.is_Atom:  # pi, E, other constants
            return self.fresh(("const", expr), "const")
        if expr.is_Add or expr.is_Mul:
            return expr.func(*map(self, expr.args))
        if expr.is_Pow:
            base, exponent = expr.args
            if exponent.is_Integer:
                return self(base) ** exponent
            if exponent.is_Rational:
                b = self(base)
                key = ("root", base, exponent.q)
                new = key not in self.symbols
                y = self.fresh(key, "root")
                if new:
                    self.relations.append(y ** exponent.q - b)
                return y ** exponent.p
            return self.fresh(("pow", expr), "pow")
        if isinstance(expr, sp.exp):
            coeff, base = expr.args[0].as_coeff_Mul()
            if not coeff.is_Rational:
                coeff, base = sp.S.One, expr.args[0]
            m = self.exp_scale.get(base, 1)
            key = ("exp", base, m)
            new = key not in self.symbols
            g = self.fresh(key, "exp")
            ginv = self.fresh(("expinv", base, m), "expinv")
            if new:
                self.relations.append(g * ginv - 1)
            power = int(coeff * m)
            return g ** power if power >= 0 else ginv ** (-power)
        if isinstance(expr, (sp.sin, sp.cos)):
            arg = expr.args[0]
            new = ("sin", arg) not in self.symbols
            s = self.fresh(("sin", arg), "sin")
            c = self.fresh(("cos", arg), "cos")
            if new:
                self.relations.append(s**2 + c**2 - 1)
            return s if isinstance(expr, sp.sin) else c
        if isinstance(expr, sp.Abs) and expr.args[0].is_extended_real:
            arg = expr.args[0]
            new = ("abs", arg) not in self.symbols
            a = self.fresh(("abs", arg), "abs")
            if new:
                self.relations.append(a**2 - self(arg) ** 2)
            return a
        # log, atan, asin, Piecewise, ...: independent atoms, no relations.
        return self.fresh(("opaque", expr), "atom")


def _integer_trig_arguments(expr, variables):
    """Rescale variables and generalize constants so trig arguments are integral.

    Each variable v whose trigonometric arguments carry coefficients with
    common denominator m is replaced globally by m*w (a change of variable).
    The rational constant part of trig arguments, with common denominator m,
    is rewritten as an integer multiple of a fresh symbol c standing for 1/m.
    Proving the generalized identity for all c implies the original one, so
    this step can lose completeness but not soundness.
    """
    trig = [a for a in expr.atoms(sp.sin, sp.cos)]
    if not trig:
        return expr, list(variables)
    scale = {}
    for atom in trig:
        for term, coeff in atom.args[0].as_coefficients_dict().items():
            if coeff.is_Rational and (term.is_Symbol or term == 1):
                scale[term] = math.lcm(scale.get(term, 1), int(coeff.q))
    change = {}
    new_vars = []
    for v in variables:
        m = scale.get(v, 1)
        if m > 1:
            w = sp.Dummy(v.name, **{k: True for k in ("positive", "negative", "real")
                                    if getattr(v, "is_" + k)})
            change[v] = m * w
            new_vars.append(w)
        else:
            new_vars.append(v)
    expr = expr.xreplace(change)
    m = scale.get(sp.S.One, 1)
    if sp.S.One in scale:
        c = sp.Dummy("c", real=True)
        new_vars.append(c)

        def generalize(atom):
            arg = sp.expand(atom.args[0])
            const, rest = arg.as_independent(*expr.free_symbols, as_Add=True)
            if const.is_Rational and const != 0:
                return atom.func(rest + const * m * c)
            return atom
        expr = expr.replace(lambda a: isinstance(a, (sp.sin, sp.cos)), generalize)
    return expr, new_vars


def algebraic_proof(diff, variables):
    """Return a certificate dict if diff is identically zero, else None."""
    expr = diff.replace(sp.tan, lambda a: sp.sin(a) / sp.cos(a))
    expr = sp.expand(expr, deep=True, power_exp=True, power_base=True,
                     log=True, mul=True, multinomial=True)
    expr, variables = _integer_trig_arguments(expr, variables)
    expr = sp.expand(expr, deep=True, trig=True, power_exp=True, mul=True, multinomial=True)
    expr = _rationalize_floats(expr)
    alg = _Algebraizer(variables)
    alg.prepare_exponentials(expr)
    image = alg(expr)
    numerator, denominator = sp.fraction(sp.together(image))
    gens = list(variables) + list(alg.symbols.values())
    numerator, denominator = sp.expand(numerator), sp.expand(denominator)
    if not alg.relations:
        if numerator == 0:
            return {"relations": [], "atoms": 0}
        return None
    gens = [g for g in gens if any(g in r.free_symbols for r in alg.relations)
            or g in numerator.free_symbols or g in denominator.free_symbols]
    basis = sp.groebner(alg.relations, *gens, order="grevlex", domain=sp.QQ)
    quotients, remainder = basis.reduce(numerator)
    if remainder != 0:
        return None
    # Cofactor check by exact expansion: numerator == sum q_j g_j. This removes
    # the reduction algorithm from the trusted base; what remains is that the
    # basis elements g_j lie in the ideal of the stated relations.
    if sp.expand(numerator - sum(q * g for q, g in zip(quotients, basis.exprs))) != 0:
        raise AssertionError("Groebner cofactor identity failed")
    _, denominator_remainder = basis.reduce(denominator)
    if denominator_remainder == 0:
        return None  # expression undefined on the whole relation variety
    return {"relations": [str(r) for r in alg.relations], "atoms": len(alg.symbols),
            "groebner_size": len(basis.exprs), "cofactor_identity_checked": True}


def algebraic_number_zero(constant):
    """Zero test for a closed-form algebraic number via its minimal polynomial.

    SymPy computes an annihilating polynomial exactly and selects the
    irreducible factor vanishing at the number with adaptive-precision root
    separation. A minimal polynomial equal to t certifies the value is 0.
    """
    if constant.atoms(sp.Function) - constant.atoms(sp.Abs) or constant.has(sp.pi, sp.E):
        return None
    t = sp.Dummy("t")
    try:
        poly = sp.minimal_polynomial(constant, t)
    except (NotImplementedError, sp.PolynomialError, ValueError):
        return None
    if sp.expand(poly - t) == 0:
        return {"minimal_polynomial": "t"}
    return None


# --------------------------------------------------------------- refutation

def _rational_in(lo, hi, u):
    lo, hi = Fraction(lo), Fraction(hi)
    value = lo + (hi - lo) * Fraction(u).limit_denominator(10**6)
    value = min(max(value, lo + (hi - lo) / 10**7), hi - (hi - lo) / 10**7)
    return sp.Rational(value.numerator, value.denominator)


def _branch_loci(diff):
    """Expressions whose sign changes can flip a branch of the claim."""
    loci = set()
    for atom in sp.preorder_traversal(diff):
        if isinstance(atom, sp.Abs) or isinstance(atom, sp.log):
            loci.add(atom.args[0])
        elif atom.is_Pow and not atom.exp.is_Integer:
            loci.add(atom.base)
        elif isinstance(atom, sp.asin):
            loci.update({atom.args[0] - 1, atom.args[0] + 1})
        elif isinstance(atom, (sp.atan, sp.tan, sp.sin, sp.cos)):
            pass
        if isinstance(atom, sp.Function) or (atom.is_Pow and atom.exp.is_negative):
            for arg in atom.args:
                den = sp.fraction(sp.together(arg))[1]
                if den.free_symbols:
                    loci.add(den)
    if diff.is_Pow and diff.exp.is_negative:
        loci.add(diff.base)
    return [g for g in loci if g.free_symbols]


def _roots_on_line(g, var, lo, hi):
    """Approximate real roots of a univariate expression on (lo, hi)."""
    lo, hi = float(lo), float(hi)
    roots = []
    try:
        poly = sp.Poly(g, var)
        coeffs = [float(c) for c in poly.all_coeffs()]
        if len(coeffs) > 1:
            for r in np.roots(coeffs):
                if abs(r.imag) < 1e-9 and lo < r.real < hi:
                    roots.append(float(r.real))
        return roots
    except (sp.PolynomialError, TypeError, ValueError):
        pass
    try:
        f = sp.lambdify(var, g, "numpy")
        grid = np.linspace(lo, hi, 2001)
        with np.errstate(all="ignore"):
            values = np.asarray(f(grid), dtype=complex) * np.ones_like(grid)
        real = np.where(np.abs(values.imag) < 1e-12, values.real, np.nan)
        for i in range(len(grid) - 1):
            if np.isfinite(real[i]) and np.isfinite(real[i + 1]) and real[i] * real[i + 1] < 0:
                a, b = grid[i], grid[i + 1]
                fa = real[i]
                for _ in range(60):
                    m = (a + b) / 2
                    fm = complex(f(m))
                    if abs(fm.imag) > 1e-12:
                        break
                    if fa * fm.real <= 0:
                        b = m
                    else:
                        a, fa = m, fm.real
                roots.append((a + b) / 2)
    except Exception:
        pass
    return roots


def candidate_points(diff, domain, rng, n_random=24, guided=True):
    variables = list(domain)
    if not variables:
        return [{}]
    def random_point():
        return {v: _rational_in(*domain[v], rng.random()) for v in variables}
    points = [random_point() for _ in range(n_random)]
    if not guided:
        return points
    # Points near each face of the box.
    for v in variables:
        for u in (1e-3, 1 - 1e-3):
            p = random_point()
            p[v] = _rational_in(*domain[v], u)
            points.append(p)
    # Structure-guided points on both sides of branch loci, along each axis.
    for g in _branch_loci(diff):
        for v in variables:
            if v not in g.free_symbols:
                continue
            for _ in range(2):
                base = random_point()
                line = g.subs({w: base[w] for w in variables if w != v})
                lo, hi = domain[v]
                width = float(hi) - float(lo)
                for root in _roots_on_line(line, v, lo, hi)[:6]:
                    for delta in (1e-2, 1e-4, 1e-7):
                        for side in (-1, 1):
                            x = root + side * delta * width
                            if float(lo) < x < float(hi):
                                p = dict(base)
                                p[v] = sp.Rational(Fraction(x).limit_denominator(10**12))
                                points.append(p)
    return points


# ------------------------------------------------------------------- kernel

def _inside(point, domain):
    """Exact membership of a rational point in the open box."""
    return all(sp.Rational(domain[v][0]) < point[v] < sp.Rational(domain[v][1]) for v in domain)


def verify(claim, *, n_random=24, seed=None, attempt_proof=True, guided=True):
    start = time.perf_counter()
    mapping = assumption_symbols(claim.domain)
    diff = sp.sympify(claim.difference()).xreplace(mapping)
    domain = {mapping[s]: claim.domain[s] for s in claim.domain}
    if seed is None:
        seed = zlib.crc32(sp.srepr(diff).encode())
    rng = random.Random(seed)

    lhs = sp.sympify(claim.lhs).xreplace(mapping)
    rhs = sp.sympify(claim.rhs).xreplace(mapping)
    witness = None
    evaluated, max_radius = 0, 0.0
    for point in candidate_points(diff, domain, rng, n_random, guided):
        if not _inside(point, domain):
            continue
        # The claim only asserts equality where both sides are real and
        # defined, so a witness must enclose each side separately.
        if enclose(lhs, point, 128) is None or enclose(rhs, point, 128) is None:
            continue
        found = certified_nonzero(diff, point)
        if found is not None:
            interval, prec = found
            witness = {"point": {str(k): str(v) for k, v in point.items()},
                       "enclosure": (str(interval.a), str(interval.b)), "prec": prec,
                       # atan/asin enclosures use widened endpoint values, not
                       # mpmath.iv outward rounding (see verification.interval).
                       "rigorous_interval": not diff.has(sp.atan, sp.asin)}
            break
        value = enclose(diff, point, 512)
        if value is not None:
            evaluated += 1
            max_radius = max(max_radius, float(value.b - value.a))

    proof, proof_error = None, None
    if attempt_proof:
        try:
            proof = algebraic_proof(diff, list(domain))
        except Exception as exc:  # proof failure costs completeness, not soundness
            proof, proof_error = None, f"{type(exc).__name__}: {exc}"[:200]
        if proof is None and not diff.free_symbols:
            proof = algebraic_number_zero(diff)

    seconds = time.perf_counter() - start
    if proof is not None and witness is not None:
        return Verdict(INCONSISTENT, "proof+witness", proof, witness, seconds=seconds)
    if proof is not None:
        method = "minimal-polynomial" if "minimal_polynomial" in proof else "groebner-algebraization"
        return Verdict(PROVED, method, proof, seconds=seconds)
    if witness is not None:
        return Verdict(REFUTED, "interval-witness", witness=witness, seconds=seconds)
    evidence = {"evaluated_points": evaluated, "max_enclosure_width_512bit": max_radius}
    if proof_error:
        evidence["proof_error"] = proof_error
    if evaluated >= 3 and max_radius < 1e-100:
        return Verdict(SUPPORTED, "interval-samples", evidence=evidence, seconds=seconds)
    return Verdict(UNDECIDED, "", evidence=evidence, seconds=seconds)


def residual_bound_on_box(poly_expr, variables, radius):
    """Certified bound on |p| over the box |v| <= radius for a polynomial p.

    Uses |sum c_m v^m| <= sum |c_m| radius^deg(m), exact in rationals.
    """
    poly = sp.Poly(_rationalize_floats(sp.expand(poly_expr)), *variables, domain=sp.QQ)
    radius = sp.Rational(radius)
    return sum(abs(c) * radius ** sum(m) for m, c in poly.terms())
