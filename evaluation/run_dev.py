"""Dev-split pilot with model-free agents: python -m evaluation.run_dev

Validates the harness, grading and analysis end to end on the public dev split.
It never touches the holdout and makes no API calls.
"""

import json
from pathlib import Path

from evaluation.analysis import certified_error, paired_difference, score, summarize, utility_p2
from evaluation.harness import load_split, run_episode
from evaluation.scripted import OracleReplay, Pipeline, WrongReplay

OUT = Path(__file__).resolve().parents[1] / "research" / "arch-002"


def main():
    tasks, refs = load_split("dev")
    by_id = {t["id"]: t for t in tasks}
    records = []
    for agent, conds in ((OracleReplay(refs), ["B"]), (WrongReplay(refs), ["B"]),
                         (Pipeline(), ["B", "C", "D"])):
        for cond in conds:
            for task in tasks:
                records.append(run_episode(agent, task, cond))
    scored = score(records, refs, by_id)
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs" / "dev_pilot.jsonl", "w") as fh:
        for s in scored:
            fh.write(json.dumps(s, default=str) + "\n")
    lines = []
    cols = ["agent", "condition", "n", "correct", "incorrect", "abstain", "certified_error_rate",
            "utility_p2", "abstention_accuracy", "brier", "gated", "tool_calls"]
    lines.append(" ".join(f"{c:>20s}" for c in cols))
    for row in summarize(scored):
        lines.append(" ".join(f"{(round(row[c], 3) if isinstance(row[c], float) else row[c])!s:>20s}" for c in cols))
    lines.append("\nPipeline by family (correct/incorrect/abstain) per condition:")
    fams = sorted({t["family"] for t in tasks})
    for cond in ("B", "C", "D"):
        cells = []
        for fam in fams:
            items = [s for s in scored if s["agent"] == "pipeline" and s["condition"] == cond and s["family"] == fam]
            c = [sum(s["outcome"] == o for s in items) for o in ("correct", "incorrect", "abstain")]
            cells.append(f"{fam}={c[0]}/{c[1]}/{c[2]}")
        lines.append(f"  {cond}: " + "  ".join(cells))
    for metric, fn in (("certified_error", certified_error), ("utility_p2", utility_p2)):
        for a, b in (("B", "C"), ("B", "D")):
            lines.append(f"pipeline {metric} {b}-{a}: {paired_difference(scored, 'pipeline', a, b, fn)}")
    incorrect = [s for s in scored if s["agent"] == "pipeline" and s["outcome"] == "incorrect"]
    lines.append("\nPipeline incorrect answers:")
    for s in incorrect:
        lines.append(f"  {s['condition']} {s['task_id']} answer={str(s['answer']['answer'])[:60]!r} "
                     f"status={s['answer']['status']} detail={s['grade_detail']}")
    text = "\n".join(lines)
    (OUT / "dev_pilot.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
