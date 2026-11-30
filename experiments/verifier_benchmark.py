"""Compare two-valued agent verifiers with the certificate kernel.

Run with python -m experiments.verifier_benchmark [--n N].

For each corpus item the label is first confirmed at 200 digits independently
of all verifiers. Metrics per verifier:

false certification   accepted although false (baselines: True; kernel: PROVED)
false rejection       rejected although true (baselines: False; kernel: REFUTED)
kernel also reports SUPPORTED/UNDECIDED, which are neither accept nor reject.
"""

import argparse
from collections import Counter, defaultdict
import random
import signal
import time

from experiments.claim_corpus import confirm_label, corpus
from verification.baselines import BASELINES
from verification.kernel import (INCONSISTENT, PROVED, REFUTED, SUPPORTED, UNDECIDED,
                                 verify)


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def timed(fn, claim, limit):
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(limit)
    start = time.perf_counter()
    try:
        return fn(claim), time.perf_counter() - start, False
    except Timeout:
        return None, time.perf_counter() - start, True
    finally:
        signal.alarm(0)


def run(n_per_family=20, limit=60, seed=20261130):
    items = corpus(n_per_family, seed)
    rng = random.Random(7)
    kept, dropped = [], []
    for fam, label, claim, witness in items:
        ok, detail = confirm_label(label, claim, witness, rng)
        (kept if ok else dropped).append((fam, label, claim, detail))
    print(f"corpus {len(items)} items, label confirmed {len(kept)}, dropped {len(dropped)}")
    for fam, label, claim, detail in dropped:
        print("  dropped", fam, label, claim.lhs, "==", claim.rhs, detail)

    rows = []
    for fam, label, claim, _ in kept:
        row = {"family": fam, "label": label}
        for name, fn in BASELINES.items():
            out, sec, to = timed(fn, claim, limit)
            row[name] = bool(out) if not to else False
            row[name + "_s"] = sec
            row[name + "_timeout"] = to
        out, sec, to = timed(verify, claim, limit)
        row["K"] = out.status if not to else UNDECIDED
        row["K_s"] = sec
        row["K_timeout"] = to
        row["K_method"] = "" if to else out.method
        rows.append(row)
    return kept, dropped, rows


def summarize(rows):
    names = list(BASELINES) + ["K"]
    fams = sorted({r["family"] for r in rows}, key=lambda f: (f[0] != "t", f))
    print("\nPer family: accepted (baselines True / kernel PROVED) out of n; kernel status counts")
    header = f"{'family':28s} {'n':>3s} " + " ".join(f"{n:>11s}" for n in names) + "  kernel P/R/S/U"
    print(header)
    for fam in fams:
        sub = [r for r in rows if r["family"] == fam]
        accepted = [sum(r[n] for r in sub) for n in BASELINES]
        k = Counter(r["K"] for r in sub)
        acc_k = k[PROVED]
        cells = " ".join(f"{a:>11d}" for a in accepted + [acc_k])
        print(f"{fam:28s} {len(sub):3d} {cells}  {k[PROVED]}/{k[REFUTED]}/{k[SUPPORTED]}/{k[UNDECIDED]}"
              + (f" INCONSISTENT {k[INCONSISTENT]}" if k[INCONSISTENT] else ""))

    true_rows = [r for r in rows if r["label"]]
    false_rows = [r for r in rows if not r["label"]]
    print(f"\nTotals: {len(true_rows)} true, {len(false_rows)} false")
    summary = {}
    for n in names:
        if n == "K":
            fc = sum(r["K"] == PROVED for r in false_rows)
            fr = sum(r["K"] == REFUTED for r in true_rows)
            tp = sum(r["K"] == PROVED for r in true_rows)
            tn = sum(r["K"] == REFUTED for r in false_rows)
        else:
            fc = sum(r[n] for r in false_rows)
            fr = sum(not r[n] for r in true_rows)
            tp = sum(r[n] for r in true_rows)
            tn = sum(not r[n] for r in false_rows)
        secs = sum(r[n + "_s"] for r in rows)
        tos = sum(r[n + "_timeout"] for r in rows)
        summary[n] = dict(fc=fc, fr=fr, tp=tp, tn=tn, seconds=secs, timeouts=tos)
        print(f"{n:12s} false-cert {fc:3d}/{len(false_rows)} ({fc/len(false_rows):.3f})  "
              f"false-reject {fr:3d}/{len(true_rows)} ({fr/len(true_rows):.3f})  "
              f"true-accept {tp:3d}  correct-reject {tn:3d}  time {secs:7.1f}s  timeouts {tos}")
    k = Counter((r["label"], r["K"]) for r in rows)
    print("kernel status by label:", dict(k))

    print("\nDerived: precision of accepted claims if a proposer emits true claims with prior pi")
    print("(uses the measured aggregate rates above; illustrative, depends on the corpus mix)")
    for n in names:
        s = summary[n]
        tpr = s["tp"] / len(true_rows)
        fpr = s["fc"] / len(false_rows)
        cells = []
        for prior in (0.5, 0.1, 0.01):
            denom = prior * tpr + (1 - prior) * fpr
            cells.append(f"pi={prior}: {prior * tpr / denom:.3f}" if denom else f"pi={prior}: n/a")
        print(f"{n:12s} TPR {tpr:.3f} FPR {fpr:.3f}  " + "  ".join(cells))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=20, help="instances per generated family")
    parser.add_argument("--limit", type=int, default=60, help="seconds per verifier call")
    parser.add_argument("--seed", type=int, default=20261130, help="corpus seed")
    args = parser.parse_args()
    _, _, rows = run(args.n, args.limit, args.seed)
    summarize(rows)


if __name__ == "__main__":
    main()
