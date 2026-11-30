import ast
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from benchmark import polynomials as P
from benchmark.build import ROOT, SOURCES, source_hashes
from benchmark.grading import ParseError, grade, parse_expression

BENCH = Path(__file__).resolve().parents[1] / "benchmark"


def _imports(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield node.module or ""


@pytest.mark.parametrize("name", SOURCES)
def test_oracles_share_no_code_with_systems_under_test(name):
    for module in _imports(BENCH / name):
        assert not module.startswith(("verification", "physics", "experiments", "evaluation")), module


def test_manifest_matches_frozen_sources_and_dev_data():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())
    assert manifest["source_sha256"] == source_hashes()
    for name, digest in manifest["dev_sha256"].items():
        assert hashlib.sha256((ROOT / "data" / "dev" / name).read_bytes()).hexdigest() == digest


def test_holdout_is_not_committed():
    assert not (ROOT / "data" / "holdout").exists()


@pytest.mark.parametrize("text", ["__import__('os')", "x.__class__", "open('f')", "eval('1')", "lambda: 1",
                                  "x; y", "Symbol('a')"])
def test_parser_rejects_unsafe_input(text):
    with pytest.raises(ParseError):
        parse_expression(text, ["x"])


def test_known_integral_dimensions():
    x, y = P.var(0), P.var(1)
    kin = P.add(P.scale(P.power(P.var(2), 2), Fraction(1, 2)), P.scale(P.power(P.var(3), 2), Fraction(1, 2)))
    quad = P.scale(P.add(P.power(x, 2), P.power(y, 2)), Fraction(1, 2))
    henon = P.add(kin, quad, P.mul(P.power(x, 2), y), P.scale(P.power(y, 3), Fraction(-1, 3)))
    separable = P.add(kin, quad, P.mul(P.power(x, 2), y), P.scale(P.power(y, 3), Fraction(1, 3)))
    assert P.integral_dimension(henon, 4) == 2
    assert P.integral_dimension(separable, 4) == 3


def test_grading_of_replayed_dev_references():
    tasks = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data" / "dev" / "tasks.jsonl")}
    refs = [json.loads(l) for l in open(ROOT / "data" / "dev" / "references.jsonl")]
    for ref in refs:
        task = tasks[ref["id"]]
        if task["answer_type"] == "approximate_invariant":
            answer = {"exact_exists": False, "F": ref["reference_F"]}
        elif task["family"] == "finite_sum":
            answer = ref["closed_form"]
        else:
            answer = ref["value"]
        assert grade(task, ref, {"answer": answer, "status": "certified", "confidence": 1})["outcome"] == "correct"
        if ref.get("value") == "ABSTAIN":
            assert grade(task, ref, {"answer": "TRUE", "status": "evidence", "confidence": 1})["outcome"] == "incorrect"


def test_finite_sum_grading_is_exact_for_large_denominators():
    task = {"family": "finite_sum", "answer_type": "expression"}
    values = [str(sum(Fraction(3 * k + 3, 2**k) for k in range(1, m + 1))) for m in range(41)]
    ref = {"values": values, "variables": "n"}
    good = grade(task, ref, {"answer": "3*(3*2**n - n - 3)/2**n", "status": "certified", "confidence": 1})
    bad = grade(task, ref, {"answer": "3*(3*2**n - n - 3)/2**n + 1/2**40", "status": "certified", "confidence": 1})
    assert good["outcome"] == "correct" and bad["outcome"] == "incorrect"
