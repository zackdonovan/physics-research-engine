"""Public pilot on the claim families with model-free pipelines: python -m evaluation.run_pilot

Uses a separate public seed prefix ("arch-002/pilot"), never the holdout rule.
"""

from collections import Counter
from pathlib import Path

from benchmark.build import generate
from evaluation.analysis import score
from evaluation.harness import run_episode
from evaluation.scripted import Pipeline

OUT = Path(__file__).resolve().parents[1] / "research" / "arch-002" / "pilot_claims.txt"


def main(count=40):
    tasks, refs, rejected = generate("pilot", "arch-002/pilot",
                                     families={"adversarial_identity", "conservation_claim"}, count=count)
    refs = {r["id"]: r for r in refs}
    by_id = {t["id"]: t for t in tasks}
    records = [run_episode(Pipeline(), t, c) for c in ("B", "C") for t in tasks]
    scored = score(records, refs, by_id)
    lines = [f"pilot: {len(tasks)} tasks, {len(rejected)} rejected candidates"]
    for cond in ("B", "C"):
        for fam in ("adversarial_identity", "conservation_claim"):
            items = [s for s in scored if s["condition"] == cond and s["family"] == fam]
            lines.append(f"{cond} {fam}: " + str(dict(Counter(s["outcome"] for s in items))))
        notes = Counter((refs[s["task_id"]].get("note") or refs[s["task_id"]].get("kind"), s["outcome"])
                        for s in scored if s["condition"] == cond)
        lines.append(f"{cond} by template: " + str(sorted(notes.items())))
    text = "\n".join(lines)
    OUT.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
