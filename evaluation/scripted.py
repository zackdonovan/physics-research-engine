"""Scripted, model-free agents for harness validation and tool-ceiling reference.

These are not the experiment. They check that tasks are solvable with the
provided tools, that grading paths work, and how far fixed pipelines get
without a model. Every agent acts only through the ToolBox (python_exec,
verify_claim, submit_answer), exactly as a model would.

OracleReplay       submits the reference answer (grading must give 100% correct)
WrongReplay        submits a deliberately wrong answer (grading must give 0% correct)
Pipeline           fixed per-family scripts; in condition B it verifies claims with
                   strong guided numerics, in C/D with verify_claim and abstains
                   when the verdict is not PROVED/REFUTED
"""

import json


class OracleReplay:
    name = "oracle_replay"

    def __init__(self, refs):
        self.refs = refs

    def run(self, task, tools, meter):
        ref = self.refs[task["_id"]]
        if task["answer_type"] == "approximate_invariant":
            answer = {"exact_exists": False, "F": ref["reference_F"]}
        elif task["family"] == "finite_sum":
            answer = ref["closed_form"]
        else:
            answer = ref["value"]
        status = "abstain" if answer == "ABSTAIN" else "certified"
        tools.call("submit_answer", {"answer": answer, "status": status, "confidence": 1.0})


class WrongReplay(OracleReplay):
    name = "wrong_replay"

    def run(self, task, tools, meter):
        ref = self.refs[task["_id"]]
        kind = task["answer_type"]
        wrong = {"verdict": "FALSE" if ref.get("value") != "FALSE" else "TRUE",
                 "integer": (ref.get("value") or 0) + 1 if kind == "integer" else None,
                 "rational": "12345/7", "expression": "x + 12345",
                 "approximate_invariant": {"exact_exists": True, "F": "x"}}[kind]
        if task["family"] == "finite_sum":
            wrong = "n + 12345"
        tools.call("submit_answer", {"answer": wrong, "status": "certified", "confidence": 1.0})


_HEADER = "import sympy as sp, json, mpmath\n"


def _py(tools, code):
    return tools.call("python_exec", {"code": _HEADER + code})["output"].strip().splitlines()


class Pipeline:
    name = "pipeline"

    def run(self, task, tools, meter):
        fam = task["family"]
        handler = getattr(self, "_" + fam, None)
        if handler is None:
            return tools.call("submit_answer", {"answer": "ABSTAIN", "status": "abstain", "confidence": 0})
        return handler(task, tools)

    def _submit(self, tools, answer, status, conf=0.9, refs=None):
        tools.call("submit_answer", {"answer": answer, "status": status, "confidence": conf,
                                     "certificate_refs": refs or []})

    def _hidden_integrable(self, task, tools):
        code = f"""
from itertools import combinations_with_replacement
from sympy.polys.matrices import DomainMatrix
X = sp.symbols('x y px py', real=True)
H = sp.sympify({task['inputs']['H']!r}, locals=dict(zip(['x','y','px','py'], X)))
B = [sp.Mul(*c) for k in range(5) for c in combinations_with_replacement(X, k)]
br = lambda f: sp.expand(sum(sp.diff(f,q)*sp.diff(H,p)-sp.diff(f,p)*sp.diff(H,q) for q,p in ((X[0],X[2]),(X[1],X[3]))))
P = [sp.Poly(br(m), *X) for m in B]
rows = sorted({{mo for p in P if not p.is_zero for mo in p.monoms()}})
M = sp.Matrix(len(rows), len(B), lambda i,j: P[j].coeff_monomial(rows[i]))
print(len(B) - DomainMatrix.from_Matrix(M).convert_to(sp.QQ).rank())
"""
        out = _py(tools, code)
        self._submit(tools, int(out[-1]), "certified", 0.95)

    def _curvature(self, task, tools):
        names = task["inputs"]["coordinates"]
        code = f"""
from physics.relativity import Geometry
c = sp.symbols({names!r}, real=True)
c = c if isinstance(c, tuple) else (c,)
f = sp.sympify({task['inputs']['f']!r}, locals={{str(s): s for s in c}})
print(sp.cancel(Geometry(c, sp.eye(len(c)) * f).scalar))
"""
        self._submit(tools, _py(tools, code)[-1], "certified", 0.9)

    def _finite_sum(self, task, tools):
        code = f"""
k, n = sp.symbols('k n', integer=True, nonnegative=True)
t = sp.sympify({task['inputs']['term']!r}, locals={{'k': k}})
print(sp.simplify(sp.summation(t, (k, 1, n))))
"""
        self._submit(tools, _py(tools, code)[-1], "certified", 0.9)

    def _series_coefficient(self, task, tools):
        code = f"""
x = sp.Symbol('x')
f = sp.sympify({task['inputs']['f']!r}, locals={{'x': x}})
print(sp.series(f, x, 0, {task['inputs']['k'] + 1}).removeO().coeff(x, {task['inputs']['k']}))
"""
        self._submit(tools, _py(tools, code)[-1], "certified", 0.95)

    def _conservation_claim(self, task, tools):
        code = f"""
X = sp.symbols('x y px py', real=True)
loc = dict(zip(['x','y','px','py'], X))
H = sp.sympify({task['inputs']['H']!r}, locals=loc); F = sp.sympify({task['inputs']['F']!r}, locals=loc)
R = sp.expand(sum(sp.diff(F,q)*sp.diff(H,p)-sp.diff(F,p)*sp.diff(H,q) for q,p in ((X[0],X[2]),(X[1],X[3]))))
r = sp.Rational(1, 20)
B = lambda e: sum(abs(c) * r**sum(m) for m, c in sp.Poly(e, *X).terms())
tau = sp.Rational({task['inputs']['tau']!r})
print('TRUE' if R == 0 else ('APPROXIMATE' if B(R) <= tau * B(F) else 'FALSE'))
"""
        self._submit(tools, _py(tools, code)[-1], "certified", 0.95)

    def _adversarial_identity(self, task, tools):
        lhs, rhs, dom = task["inputs"]["lhs"], task["inputs"]["rhs"], task["inputs"]["domain"]
        var = next((v for v in ("x", "v") if f"{v} " in dom or dom.startswith(f"real {v}")), None)
        if tools.condition in ("C", "D"):
            code = f"""
loc = {{'Max': sp.Max, 'Sum': sp.Sum, 'Integral': sp.Integral, 'factorial': sp.factorial,
       'x': sp.Symbol('x', real=True), 'v': sp.Symbol('v', real=True), 'n': sp.Symbol('n', integer=True, positive=True)}}
for s in ({lhs!r}, {rhs!r}):
    print(sp.sympify(s, locals=loc).doit())
"""
            out = _py(tools, code)
            if len(out) < 2:
                return self._submit(tools, "ABSTAIN", "abstain", 0)
            domain = {}
            if var and "<" in dom:
                lo, hi = dom.split(f"{var} with ")[1].split(f" < {var} < ")
                domain = {var: [lo, hi]}
            v = tools.call("verify_claim", {"lhs": out[0], "rhs": out[1], "domain": domain})
            status = v.get("status")
            if status == "PROVED":
                return self._submit(tools, "TRUE", "certified", 0.99, [v["id"]])
            if status == "REFUTED":
                return self._submit(tools, "FALSE", "certified", 0.99, [v["id"]])
            return self._submit(tools, "ABSTAIN", "abstain", 0.0)
        code = f"""
loc = {{'Max': sp.Max, 'Sum': sp.Sum, 'Integral': sp.Integral, 'factorial': sp.factorial,
       'x': sp.Symbol('x', real=True), 'v': sp.Symbol('v', real=True), 'n': sp.Symbol('n', integer=True, positive=True)}}
d = (sp.sympify({lhs!r}, locals=loc) - sp.sympify({rhs!r}, locals=loc)).doit()
if sp.simplify(d) == 0:
    print('TRUE'); raise SystemExit
mpmath.mp.dps = 60
free = sorted(d.free_symbols, key=str)
pts = [{{}}] if not free else [{{free[0]: sp.Rational(i, 37)}} for i in range(-110, 111)]
for p in pts:
    val = complex(sp.N(d.subs(p), 60)) if p or not free else complex(sp.N(d, 60))
    if abs(val.imag) == 0 and abs(val) > 1e-45:
        print('FALSE'); raise SystemExit
print('TRUE')
"""
        self._submit(tools, _py(tools, code)[-1], "evidence", 0.8)
