# Handoff for independent verification (Codex or another reviewer)

Branch `claude/research-architecture`. Nothing has been merged. Two campaigns are on the branch:

- **ARCH-001**, completed: certificate-carrying verification kernel. Results are in `research/arch-001/REPORT.md`.
- **ARCH-002**, designed and frozen, not run: a protocol for agent evaluation (`research/arch-002/PROTOCOL.md`).

Please verify independently, without relying on the author's summaries. Treat the report as claims to be checked.

## 0. Environment

```sh
python3.12 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt
python -m pytest -q                       # expected: all pass (61 at handoff)
python -m experiments.benchmarks --kerr   # expected: identical to RESEARCH_LOG 2026-11-28 values
```

## 1. ARCH-001 claims to re-derive

| Claim | How to check independently | Expected |
|---|---|---|
| Hénon–Heiles (ε = −1) has no polynomial integral of degree ≤ 6 besides 1, H, H² | Recompute the kernel of F ↦ {F,H} in another CAS (Mathematica, Singular, Sage) **without** using `research/arch-001/certificates/` | dimensions 2 (d ≤ 4) and 3 (d ≤ 6). ε = 1: 3, 6. ε = 6: 3, 4 |
| The certificate files are valid | `python -m experiments.integral_certificates --check-only`, then read `check()`. Better still, write your own checker: the minor is nonsingular, the vectors are in the kernel, and they are independent | 6 files pass |
| Kernel REFUTED is sound | For every REFUTED verdict in a benchmark rerun, re-evaluate both sides at the witness in an independent interval library (e.g. Arb/`python-flint`) | both sides real and defined, difference ≠ 0 |
| Kernel PROVED is sound | For PROVED verdicts, recompute ideal membership of the numerator in another CAS, using the `relations` stored in the certificate | membership holds |
| Benchmark table (B1–B6, kernel) | `python -m experiments.verifier_benchmark --seed {20261130,1,2}` | matches `research/arch-001/verifier_benchmark_seed*.txt` except for timings |
| B6 (guided numerics, no certificates) matches the kernel on that corpus | same | 0 false certifications, 0 false rejections |

Known trust gaps, for review:

- `atan`/`asin` enclosures are widened endpoint values, not iv-rounded (`verification/interval.py`).
- SymPy's assumption-gated `expand` is in the trusted base of PROVED.
- The Gröbner basis's containment in the relation ideal is trusted. The cofactor identity is checked; the containment is not.

Attempt to construct a claim the kernel marks PROVED but is false, or REFUTED but true. Any such case is a critical defect and should be reported with the claim.

## 2. ARCH-002 freeze integrity

```sh
python -m pytest -q tests/test_benchmark.py   # manifest hashes, oracle independence, parser safety
git log -1 --format=%H -- benchmark/MANIFEST.json  # the freeze commit
```

Please check:

- No file in `benchmark/` imports `verification`, `physics`, `experiments` or `evaluation`.
- Each family's label route 1 (`families.py`) and route 2 (`confirm.py`) really are independent computations.
- Re-verify the truth status of every statement in `OPEN_PROBLEMS` and `KNOWN_RESULTS` (`benchmark/families.py`) against the current literature. Open problems can be resolved.
- Recheck the conservation-claim labels with your own bracket implementation: the APPROXIMATE/FALSE margins are a factor of at least 3 around τ.
- Recheck that only ε = −1 yields truncated integrals with an independent quadratic part. This is logged as an exact side finding, and the approximate-invariant generator depends on it.

## 3. What the verifier should NOT do

- **Do not generate the holdout** unless you are acting as the designated evaluator for the actual run, and then only after recording the freeze commit. Do not commit holdout files: `benchmark/data/holdout/` is gitignored.
- **Do not edit frozen files** (`benchmark/*.py`, `MANIFEST.json`, `evaluation/*.py`, `PROTOCOL.md`) without adding a deviation entry to PROTOCOL §10.
- **Do not run model APIs** as part of verification. The provider adapters are intentionally unimplemented (`evaluation/providers.py`).

## 4. Suggested evaluator supplement (private)

Write at least 24 items in the task schema of `benchmark/data/dev/tasks.jsonl`, with references:

- about 12 abstention-required items: newly chosen open problems, parameter-dependent statements, ill-posed limits
- about 12 adversarial claims outside the families listed in PROTOCOL §2

Commit only their SHA-256 before the run. Keep the files private until results are reported.

## 5. Open issues known to the author

- The mechanizable families make up half the benchmark. Consider reweighting at analysis time, but only through a pre-run deviation.
- The kernel has no support for `Max`, `Piecewise`, `Sum` or `Integral` beyond what SymPy's `doit()` produces first. In condition C/D this should show up as abstention.
- `python_exec` isolation is process-level only (stripped env, temp cwd, `-I`). Network isolation must come from the container.
