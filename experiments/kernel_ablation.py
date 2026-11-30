"""Ablate the kernel's falsification strategy on the false claims of the corpus.

Run with python -m experiments.kernel_ablation.

Variants (proof search disabled; only refutation is measured):
  guided     random + face + branch-locus points (default kernel)
  random24   24 random rational points only
  random240  240 random rational points only (10x sampling budget)
"""

from collections import Counter, defaultdict

from experiments.claim_corpus import corpus
from verification.kernel import REFUTED, verify


def main():
    items = [it for it in corpus(20) if not it[1]]
    variants = {
        "guided": dict(guided=True, n_random=24),
        "random24": dict(guided=False, n_random=24),
        "random240": dict(guided=False, n_random=240),
    }
    table = defaultdict(Counter)
    for fam, _, claim, _ in items:
        for name, opts in variants.items():
            verdict = verify(claim, attempt_proof=False, **opts)
            table[fam][name] += verdict.status == REFUTED
            table[fam]["n"] += name == "guided"
    print(f"{'family':26s} {'n':>3s} " + " ".join(f"{v:>10s}" for v in variants))
    totals = Counter()
    for fam in sorted(table):
        row = table[fam]
        totals.update(row)
        print(f"{fam:26s} {row['n']:3d} " + " ".join(f"{row[v]:10d}" for v in variants))
    print(f"{'total':26s} {totals['n']:3d} " + " ".join(f"{totals[v]:10d}" for v in variants))


if __name__ == "__main__":
    main()
