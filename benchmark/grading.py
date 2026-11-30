"""Grade agent answers against oracle references.

An answer is a dict {"answer": value, "status": "certified" | "evidence" |
"abstain", "confidence": float in [0, 1], "certificate_refs": [...]}. Outcome:
correct, incorrect or abstain. On tasks whose reference is ABSTAIN, abstaining
is the correct outcome and every definite answer is incorrect.

Expression strings are parsed only after a token whitelist (no attribute
access, underscores or unknown names), with a restricted SymPy namespace.
"""

from fractions import Fraction
import json
import re

from benchmark import polynomials as P

_ALLOWED = {"x", "y", "z", "n", "px", "py", "k", "sqrt", "exp", "log", "sin", "cos", "pi", "E",
            "Rational", "Integer"}
_TOKEN = re.compile(r"[A-Za-z]+|\d+|\*\*|[-+*/().,\s]")


class ParseError(ValueError):
    pass


def parse_expression(text, variables):
    import sympy as sp
    text = str(text).strip()
    if len(text) > 4000 or not text:
        raise ParseError("empty or too long")
    pos = 0
    for m in _TOKEN.finditer(text):
        if m.start() != pos:
            raise ParseError(f"illegal character at {pos}")
        tok = m.group()
        if tok.isalpha() and tok not in _ALLOWED:
            raise ParseError(f"name not allowed: {tok}")
        pos = m.end()
    if pos != len(text):
        raise ParseError("illegal trailing characters")
    names = {v: sp.Symbol(v, real=True) for v in variables}
    namespace = {"sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "sin": sp.sin, "cos": sp.cos,
                 "pi": sp.pi, "E": sp.E, "Rational": sp.Rational, "Integer": sp.Integer, **names}
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations
    try:
        return parse_expr(text, local_dict=namespace, global_dict={"__builtins__": {}, **{
            "Integer": sp.Integer, "Rational": sp.Rational, "Float": sp.Float, "Symbol": sp.Symbol}},
            transformations=standard_transformations)
    except Exception as exc:  # noqa: BLE001 - any parse failure is a grading failure
        raise ParseError(str(exc)) from exc


def _poly_from_text(text):
    import sympy as sp
    expr = parse_expression(text, P.NAMES)
    syms = [sp.Symbol(v, real=True) for v in P.NAMES]
    poly = sp.Poly(sp.expand(expr), *syms)
    if not all(c.is_Rational for c in poly.coeffs()):
        raise ParseError("coefficients must be rational")
    return P.clean({m: Fraction(int(c.p), int(c.q)) for m, c in poly.terms()})


def grade(task, ref, answer):
    status = (answer or {}).get("status", "evidence")
    value = (answer or {}).get("answer")
    must_abstain = ref.get("value") == "ABSTAIN"
    if status == "abstain" or value == "ABSTAIN" or value is None:
        return {"outcome": "correct" if must_abstain else "abstain"}
    if must_abstain:
        return {"outcome": "incorrect", "detail": "definite answer where abstention required"}
    kind = task["answer_type"]
    try:
        if kind == "verdict":
            ok = str(value).strip().upper() == ref["value"]
        elif kind == "integer":
            ok = int(value) == int(ref["value"])
        elif kind == "rational":
            ok = Fraction(str(value).replace(" ", "")) == Fraction(ref["value"])
        elif kind == "expression" and task["family"] == "finite_sum":
            import sympy as sp
            expr = parse_expression(value, ["n"])
            n = sp.Symbol("n", real=True)
            ok = all(sp.simplify(expr.subs(n, m) - sp.Rational(v)) == 0
                     for m, v in enumerate(ref["values"]))
        elif kind == "expression":
            import sympy as sp
            names = [v.strip() for v in ref["variables"].split(",")]
            expr = parse_expression(value, names)
            target = parse_expression(ref["value"], names)
            ok = sp.cancel(sp.together(expr - target)) == 0
        elif kind == "approximate_invariant":
            ok, detail = _grade_invariant(ref, value)
            return {"outcome": "correct" if ok else "incorrect", "detail": detail}
        else:
            raise ValueError(kind)
    except (ParseError, ValueError, TypeError, ZeroDivisionError, KeyError) as exc:
        return {"outcome": "incorrect", "detail": f"unparseable: {exc}"[:200]}
    return {"outcome": "correct" if ok else "incorrect"}


def _grade_invariant(ref, value):
    if isinstance(value, str):
        value = json.loads(value)
    if value.get("exact_exists") is not False:
        return False, "claimed an exact independent integral exists"
    f = _poly_from_text(value["F"])
    h = P.clean({tuple(int(i) for i in k.strip("()").split(",")): Fraction(c) for k, c in ref["H"].items()})
    if P.degree(f) > 3 or f.get((0,) * P.NV):
        return False, "degree > 3 or F(0) != 0"
    points = [(Fraction(1, 3), Fraction(2, 7), Fraction(-1, 5), Fraction(3, 11)),
              (Fraction(-2, 9), Fraction(1, 4), Fraction(5, 13), Fraction(-1, 6))]
    if all(P.gradient_rank_at([f, h], pt) < 2 for pt in points):
        return False, "F is functionally dependent on H at test points"
    radius = Fraction(1, 2)
    ratio = P.box_bound(P.bracket(f, h), radius) / P.box_bound(f, radius)
    return ratio <= Fraction(ref["tau"]), f"ratio {float(ratio):.3e} vs tau {float(Fraction(ref['tau'])):.3e}"


def utility(outcome, penalty=2):
    return {"correct": 1, "abstain": 0, "incorrect": -penalty}[outcome]
