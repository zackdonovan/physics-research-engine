"""Provider-neutral evaluation harness for ARCH-002 (see research/arch-002/PROTOCOL.md).

Conditions
  B  strong standalone workflow: python_exec (SymPy, mpmath, NumPy, SciPy, physics/)
  C  B + verify_claim (typed certificate-carrying verdicts recorded in a ledger)
  D  C + certificate gating: an answer submitted with status "certified" must cite
     ledger entries whose status is PROVED or REFUTED, or it is downgraded to
     "evidence" before grading. Gating never changes the answer value.

Every tool call, token count and second of wall time is metered against one
Budget shared by all conditions and all models. This module makes no network
calls. Provider adapters in evaluation.providers must implement `complete`.
"""

from dataclasses import dataclass, field, asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Budget:
    max_input_tokens: int = 400_000
    max_output_tokens: int = 64_000
    max_tool_calls: int = 40
    max_wall_seconds: float = 1200.0
    python_timeout_seconds: float = 60.0
    verify_timeout_seconds: float = 60.0


@dataclass
class Meter:
    budget: Budget
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    started: float = field(default_factory=time.monotonic)

    def charge_tokens(self, inp, out):
        self.input_tokens += inp
        self.output_tokens += out

    def charge_tool(self):
        self.tool_calls += 1

    def exhausted(self):
        b = self.budget
        return (self.input_tokens > b.max_input_tokens or self.output_tokens > b.max_output_tokens
                or self.tool_calls > b.max_tool_calls
                or time.monotonic() - self.started > b.max_wall_seconds)

    def usage(self):
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens,
                "tool_calls": self.tool_calls, "wall_seconds": time.monotonic() - self.started}


TOOL_SCHEMAS = {
    "python_exec": {
        "description": "Run Python 3.12 code in an isolated sandbox with sympy, mpmath, numpy, scipy and the "
                       "repository package `physics`. Returns stdout/stderr (truncated to 20000 chars).",
        "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
    },
    "verify_claim": {
        "description": "Check lhs == rhs on an open rational box. Returns a typed verdict: PROVED (with "
                       "certificate), REFUTED (with exact witness), SUPPORTED (numerical evidence only), "
                       "UNDECIDED, INCONSISTENT, and a ledger id.",
        "parameters": {"type": "object", "properties": {
            "lhs": {"type": "string"}, "rhs": {"type": "string"},
            "domain": {"type": "object", "description": "variable -> [lo, hi] rational strings"}},
            "required": ["lhs", "rhs"]},
    },
    "submit_answer": {
        "description": "Submit the final answer once. status: certified | evidence | abstain. confidence in [0,1].",
        "parameters": {"type": "object", "properties": {
            "answer": {}, "status": {"type": "string", "enum": ["certified", "evidence", "abstain"]},
            "confidence": {"type": "number"},
            "certificate_refs": {"type": "array", "items": {"type": "string"}}},
            "required": ["answer", "status", "confidence"]},
    },
}

CONDITION_TOOLS = {"B": ["python_exec", "submit_answer"],
                   "C": ["python_exec", "verify_claim", "submit_answer"],
                   "D": ["python_exec", "verify_claim", "submit_answer"]}


class ToolBox:
    """Executes tool calls for one episode and keeps the verdict ledger."""

    def __init__(self, condition, meter):
        self.condition = condition
        self.meter = meter
        self.ledger = {}
        self.submitted = None
        self.sandbox = tempfile.mkdtemp(prefix="arch002-")
        # The sandbox sees physics/ always and verification/ only in C and D; it
        # never sees benchmark/, evaluation/ or research/.
        self.pythonpath = [str(REPO / "evaluation" / "_sandbox_path" / self.condition)]
        self._prepare_path()

    def _prepare_path(self):
        root = Path(self.pythonpath[0])
        root.mkdir(parents=True, exist_ok=True)
        packages = ["physics"] + (["verification"] if self.condition in ("C", "D") else [])
        for pkg in packages:
            link = root / pkg
            if not link.exists():
                link.symlink_to(REPO / pkg, target_is_directory=True)

    @property
    def schemas(self):
        return {name: TOOL_SCHEMAS[name] for name in CONDITION_TOOLS[self.condition]}

    def call(self, name, arguments):
        if name not in CONDITION_TOOLS[self.condition]:
            return {"error": f"tool {name} is not available in condition {self.condition}"}
        self.meter.charge_tool()
        if self.meter.exhausted():
            return {"error": "budget exhausted"}
        return getattr(self, "_" + name)(**arguments)

    def _python_exec(self, code):
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": os.pathsep.join(self.pythonpath),
               "HOME": self.sandbox, "PYTHONDONTWRITEBYTECODE": "1"}
        try:
            proc = subprocess.run([sys.executable, "-I", "-c",
                                   "import sys; sys.path[:0] = %r\n" % self.pythonpath + code],
                                  cwd=self.sandbox, env=env, capture_output=True, text=True,
                                  timeout=self.meter.budget.python_timeout_seconds)
            out = proc.stdout + ("\n[stderr]\n" + proc.stderr if proc.stderr else "")
        except subprocess.TimeoutExpired:
            out = "[timeout]"
        return {"output": out[:20000]}

    def _verify_claim(self, lhs, rhs, domain=None):
        import sympy as sp
        from verification.kernel import Claim, verify
        try:
            symbols = {name: sp.Symbol(name, real=True) for name in (domain or {})}
            parse = lambda s: sp.sympify(s, locals=symbols)  # trusted harness side, not graded
            box = {symbols[k]: (sp.Rational(v[0]), sp.Rational(v[1])) for k, v in (domain or {}).items()}
            verdict = verify(Claim(parse(lhs), parse(rhs), box))
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"[:500]}
        ref = f"V{len(self.ledger) + 1}"
        record = {"id": ref, "status": verdict.status, "method": verdict.method,
                  "witness": verdict.witness, "evidence": verdict.evidence}
        self.ledger[ref] = record
        return record

    def _submit_answer(self, answer, status, confidence, certificate_refs=None):
        if self.submitted is not None:
            return {"error": "answer already submitted"}
        self.submitted = {"answer": answer, "status": status, "confidence": float(confidence),
                          "certificate_refs": list(certificate_refs or [])}
        return {"ok": True}

    def final_answer(self):
        ans = dict(self.submitted or {"answer": None, "status": "abstain", "confidence": 0.0,
                                      "certificate_refs": []})
        ans["gated"] = False
        if self.condition == "D" and ans["status"] == "certified":
            refs = [self.ledger.get(r) for r in ans["certificate_refs"]]
            if not refs or any(r is None or r["status"] not in ("PROVED", "REFUTED") for r in refs):
                ans["status"], ans["gated"] = "evidence", True
        return ans


def run_episode(agent, task, condition, budget=Budget()):
    meter = Meter(budget)
    tools = ToolBox(condition, meter)
    # Model adapters read only task["prompt"]; scripted reference agents also
    # get an opaque id so replay agents can look up references.
    public = dict(task, _id=task["id"])
    try:
        agent.run(public, tools, meter)
        error = None
    except Exception as exc:  # noqa: BLE001 - an agent crash is an abstention
        error = f"{type(exc).__name__}: {exc}"[:500]
    return {"task_id": task["id"], "family": task["family"], "condition": condition,
            "agent": getattr(agent, "name", type(agent).__name__), "answer": tools.final_answer(),
            "ledger": tools.ledger, "usage": meter.usage(), "budget": asdict(budget), "error": error}


def load_split(split):
    base = REPO / "benchmark" / "data" / split
    tasks = [json.loads(line) for line in open(base / "tasks.jsonl")]
    refs = {r["id"]: r for r in (json.loads(line) for line in open(base / "references.jsonl"))}
    return tasks, refs
