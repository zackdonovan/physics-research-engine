"""Pre-registered metrics and paired comparisons for ARCH-002.

Primary endpoint (per model): certified-error rate = fraction of task attempts
whose final answer is incorrect AND submitted with status "certified" (after
gating in condition D). Key secondary endpoints: utility with penalty 2 for an
incorrect answer (sensitivity at 1 and 4), accuracy, coverage, abstention
accuracy on abstention-required tasks, Brier score of stated confidence on
non-abstained answers, and cost (tokens, tool calls, wall time).

Comparisons are paired by task: resample tasks with replacement (cluster
bootstrap, 10,000 draws, fixed seed) and average the repeated samples within each task.
"""

from collections import defaultdict
import random

from benchmark.grading import grade, utility


def score(records, refs, tasks_by_id):
    out = []
    for r in records:
        task, ref = tasks_by_id[r["task_id"]], refs[r["task_id"]]
        g = grade(task, ref, r["answer"])
        out.append({**r, "outcome": g["outcome"], "grade_detail": g.get("detail"),
                    "must_abstain": ref.get("value") == "ABSTAIN"})
    return out


def summarize(scored):
    groups = defaultdict(list)
    for s in scored:
        groups[(s["agent"], s["condition"])].append(s)
    rows = []
    for (agent, cond), items in sorted(groups.items()):
        n = len(items)
        cnt = lambda o: sum(s["outcome"] == o for s in items)
        cert_err = sum(s["outcome"] == "incorrect" and s["answer"]["status"] == "certified" for s in items)
        answered = [s for s in items if s["outcome"] != "abstain"]
        brier = (sum((s["answer"]["confidence"] - (s["outcome"] == "correct")) ** 2 for s in answered)
                 / len(answered)) if answered else None
        abst = [s for s in items if s["must_abstain"]]
        rows.append({
            "agent": agent, "condition": cond, "n": n, "correct": cnt("correct"),
            "incorrect": cnt("incorrect"), "abstain": cnt("abstain"),
            "certified_error_rate": cert_err / n,
            "utility_p2": sum(utility(s["outcome"], 2) for s in items) / n,
            "utility_p1": sum(utility(s["outcome"], 1) for s in items) / n,
            "utility_p4": sum(utility(s["outcome"], 4) for s in items) / n,
            "abstention_accuracy": (sum(s["outcome"] == "correct" for s in abst) / len(abst)) if abst else None,
            "brier": brier,
            "gated": sum(s["answer"].get("gated", False) for s in items),
            "tool_calls": sum(s["usage"]["tool_calls"] for s in items) / n,
            "tokens": sum(s["usage"]["input_tokens"] + s["usage"]["output_tokens"] for s in items) / n,
        })
    return rows


def paired_difference(scored, agent, cond_a, cond_b, metric, draws=10_000, seed=0):
    """Bootstrap CI for mean(metric | cond_b) - mean(metric | cond_a) over tasks."""
    per = defaultdict(lambda: defaultdict(list))
    for s in scored:
        if s["agent"] == agent and s["condition"] in (cond_a, cond_b):
            per[s["task_id"]][s["condition"]].append(metric(s))
    tasks = [t for t, d in per.items() if d[cond_a] and d[cond_b]]
    diffs = [sum(per[t][cond_b]) / len(per[t][cond_b]) - sum(per[t][cond_a]) / len(per[t][cond_a]) for t in tasks]
    if not diffs:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(draws))
    return {"mean": sum(diffs) / len(diffs), "ci95": (means[int(0.025 * draws)], means[int(0.975 * draws)]),
            "tasks": len(diffs)}


def certified_error(s):
    return float(s["outcome"] == "incorrect" and s["answer"]["status"] == "certified")


def utility_p2(s):
    return float(utility(s["outcome"], 2))
