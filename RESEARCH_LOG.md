# Research log

## 2026-11-28 — Initial validation baseline

**Question.** Can the symbolic and numerical implementations recover standard mechanics and curvature results?

**Method.** Run `python -m pytest -q` and `python -m experiments.benchmarks --kerr` with Python 3.12. The mechanics experiment compares 257 uniformly spaced samples on `[0, 4π]` to analytic phase-space trajectories. The Kepler ellipse uses unit test mass, `GM = 1`, semimajor axis 1 and eccentricity 0.5. Its eccentric anomaly solves `E − e sin(E) = t` with a checked residual below `1e-13`. The oscillator uses unit mass and frequency.

| Relative tolerance | Absolute tolerance | Oscillator max error | Kepler max error |
| --- | --- | --- | --- |
| 1e-5 | 1e-7 | 1.885e-5 | 3.497e-4 |
| 1e-7 | 1e-9 | 1.895e-7 | 9.791e-6 |
| 1e-9 | 1e-11 | 1.955e-9 | 8.554e-8 |

Errors are maximum Euclidean phase-space errors on the sample grid. A separate Kepler run at relative tolerance `1e-11` and absolute tolerance `1e-13` gave maximum energy and angular momentum drifts of `8.429e-11` and `1.398e-10`. The residuals for both Runge–Lenz components vanished. The Jacobian of energy and angular momentum had generic rank two, with zero mutual bracket and zero conservation residuals away from the collision singularity.

**Curvature.** The black-hole benchmarks use signature `(-,+,+,+)`, geometrized units, and coordinates `(t,r,θ,φ)`. Schwarzschild uses the exterior `r > 2M` away from the polar coordinate singularities. Its Ricci tensor is zero and the Kretschmann scalar is `48 M²/r⁶`. Kerr uses Boyer–Lindquist coordinates with mass `M = 1`. At `(a,r,θ) = (1/2,4,π/2)` and `(3/4,3,π/3)`, with `t = φ = 0`, exact differentiation gave zero Ricci tensors and zero residual against the closed-form invariant. The zero-spin metric limit also matched Schwarzschild symbolically.

**Initial test failure.** The unit-sphere Riemann check used structural equality and failed on an equivalent trigonometric form. The test now simplifies the symbolic difference on the regular chart.

**Limits.** Fully symbolic Kerr curvature was outside the scope of this run. The two point checks leave the general Kerr identity unverified by this implementation. The adaptive convergence experiment measures finite-time error reduction as tolerances change. It does not estimate fixed-step order or long-time conservation. Symbolic rank can depend on parameter values and gives no conclusion about trajectories on rank-deficient sets. Failure to simplify an expression to zero can be inconclusive. These checks establish a benchmark baseline for future research.

**Reference formulas.** Goldstein, Poole and Safko, *Classical Mechanics*, 3rd ed., chapters 3 and 9, for the Kepler orbit and canonical mechanics. Carroll, *Lecture Notes on General Relativity*, sections 3 and 7, for curvature conventions and black-hole metrics. Henry, *Kretschmann Scalar for a Kerr–Newman Black Hole*, for the invariant in the zero-charge limit.

- https://arxiv.org/abs/gr-qc/9712019
- https://arxiv.org/abs/astro-ph/9912320

## 2026-11-28 — PR #1 audit corrections

The [independent audit](https://github.com/zackdonovan/physics-research-engine/pull/1#issuecomment-7243941488) identified two merge blockers. Running the new mechanics regressions against the audited implementation produced 14 failures.

- **Functional independence.** The audit's two smooth Piecewise candidates have disjoint derivative support. The Jacobian has rank at most one at every point, but entrywise symbolic rank returned two. The diagnostic now returns `generic_rank=None` when a candidate or its Jacobian contains Piecewise structure. Conservation residuals and pairwise brackets remain available as symbolic expressions. This diagnostic makes no branch-feasibility claim.
- **Parameter substitution.** String and expression keys could rewrite the canonical Hamiltonian, and symbolic values could introduce phase or time dependence before differentiation. Trajectories now accept only the Hamiltonian's free parameter symbols, excluding all canonical and time symbols, with provably finite real numeric values. The regressions check rejected input and confirm the analytic free-particle endpoint with a valid exact rational mass.

**Verification.** With the pinned Python 3.12 environment, `python -m pytest -q` passed all 28 tests. `python -m experiments.benchmarks --kerr` reproduced the numerical errors and drifts above, the Kepler rank and conservation checks, the symbolic Schwarzschild results, and both exact Kerr point checks.

## 2026-11-30 — ARCH-001: certificate-carrying verdicts (branch `claude/research-architecture`)

**Hypothesis.** AI tool-use verification fails mainly because outcomes are two-valued and uncertified. Three-valued verdicts carrying certificates should remove false certifications at a bounded cost in decisiveness, and should stop false discoveries in a generate-and-verify loop. The full write-up is in [research/arch-001/REPORT.md](research/arch-001/REPORT.md).

**Commands.** `python -m experiments.verifier_benchmark --seed {20261130,1,2}`, `python -m experiments.kernel_ablation`, `python -m experiments.integral_discovery`, `python -m pytest -q` (39 passed), and `python -m experiments.benchmarks --kerr` (reproduced every value of the 2026-11-28 baseline).

**Results.**

- *Numerical evidence.* On 389 labeled claims per seed, the kernel (`verification/kernel.py`) made 0 false certifications and 0 false rejections on every seed. It refuted all 177 false claims with interval-certified rational witnesses, proved 192 of 212 true claims and returned SUPPORTED for the other 20 (all atan identities).
- *Baselines.* Numerical agent checks falsely certified 40–46 of 177 claims (float spot checks) and 21 of 177 (30-digit relative tolerance). `simplify==0` made 0 false certifications but 26–27 false rejections, with no witnesses.
- *Ablation.* Branch-locus-guided falsification is necessary for regional failures: 20/20 refuted, against 0/20 with 24 random points and 1/20 with 240.
- *Exact results.* The kernel of {·,H} over QQ is spanned by 1, H and H² for Hénon–Heiles (ε = −1) at degree ≤ 6, which certifies that no other polynomial integral of degree ≤ 6 exists. Dimensions are 3 and 6 for ε = 1, and 3 and 4 for ε = 6, at degree ≤ 4 and ≤ 6 respectively.
- *Discovery loop.* SVD discovery found spurious integrals at radius ≤ 0.03, including in the integrable controls. A trajectory check accepted 3 of 7 candidates. The kernel refuted all 7 with witnesses and gave certified residual bounds, which reclassify them as approximate (Birkhoff-type) invariants.

**Failed or inconclusive checks.**

- The first kernel did not relate trig arguments with constant phase offsets: 18, 16 and 14 of 20 multi-angle identities proved, depending on seed. A first fix still missed integer offsets. Both are now fixed with regression tests.
- B1 shows no false certifications, so the kernel's soundness advantage over symbolic simplification alone is not demonstrated. The measured advantage is over the numerical fallbacks agents add, plus witnesses and zero false rejections.
- Identities that rely on atan, asin or log relations remain unproved (SUPPORTED).
- The corpus mix is synthetic, so results are reported per family.
- No language model was run, because no additional API charges were allowed. A pre-registered model-in-the-loop comparison is described in the report.

## 2026-11-30 — ARCH-001 audit (second pass)

**Hypothesis.** The certificate kernel's verdicts are sound under the stated semantics, and the benchmark does not disadvantage the baselines artificially.

**Commands.**

- `python -m pytest -q` (43 passed)
- `python -m experiments.verifier_benchmark --seed {20261130,1,2}`
- `python -m experiments.kernel_ablation`
- `python -m experiments.integral_discovery`
- `python -m experiments.integral_certificates`

**Results.**

- *Soundness defect, now fixed.* REFUTED had been certified from the auto-simplified difference. This refuted vacuously true claims such as `sqrt(x−6)+1 == sqrt(x−6)` on (−5, 5). Witnesses now need separate real enclosures of both sides and exact membership in the open box.
- *Proof checking.* Gröbner proofs now check an exact cofactor identity.
- *Exact certificates.* The integral certificates (a nonsingular minor plus independent null vectors) were exported for ε ∈ {−1, 1, 6} and d ∈ {4, 6}. An independent Fraction-arithmetic checker passes all six.
- *Corpus rerun.* The kernel's results are unchanged: 0 false certifications, 0 false rejections, 192 PROVED and 20 SUPPORTED.
- *Stronger baselines.* B5 (60 digits, 100 points, absolute and relative tolerance 1e-45) falsely certified 19–20 of 177, all of them regional failures. B6 (B5 on the kernel's guided points, no certificates) made 0 false certifications and 0 false rejections and accepted all 212 true claims.

**Interpretation.** On this corpus the empirical gain is explained by the falsification strategy, not by certificates. The value of certificates is formal: PROVED versus SUPPORTED, and independence from tolerances. It is not measured here.

**Exact side finding.** Among the cubic perturbations x²y + εy³/3 with ε ∈ {−1, 2, −3/2, 1/2}, and among four random cubics, only ε = −1 (Hénon–Heiles) has a degree-4 truncated integral whose quadratic part is independent of H₂.

**Inconclusive.** Robustness against near-identities finer than 10⁻⁴⁵ is argued, not measured. The corpus has no vacuous, Piecewise or special-function items.

## 2026-11-30 — ARCH-002: frozen agent-evaluation benchmark and protocol (not run)

**Hypothesis to test later.** Certificate-carrying verification lowers an agent's certified-error rate relative to a strong standalone symbolic and numerical workflow. The test uses budgets matched across Claude and GPT. The protocol, endpoints and analysis are pre-registered in [research/arch-002/PROTOCOL.md](research/arch-002/PROTOCOL.md).

**What was built.**

- *Benchmark (`benchmark/`).* Eight families: hidden integrable systems, approximate invariants, adversarial identities, curvature of conformally flat metrics, finite sums, series coefficients, abstention-required statements and conservation claims. Oracles use exact Fraction arithmetic or formulas independent of the systems under test, and each label is confirmed by a second route.
- *Splits and freeze.* The dev split has 48 tasks. A frozen manifest pins it. The holdout is generated only from an evaluator secret.
- *Evaluation (`evaluation/`).* A harness for conditions B, C and D, the pre-registered analysis, provider adapters that are not implemented, and model-free pilots.

**Commands.**

- `python -m benchmark.build --split dev`: 48 tasks, 0 rejected.
- `python -m pytest -q`: 61 passed.
- `python -m evaluation.run_dev`
- `python -m evaluation.run_pilot`

**Results (model-free; harness validation only).**

- *Grading.* Oracle replay scores 48/48 on dev and wrong replay 0/48.
- *Dev pipeline.* The fixed pipeline scored 39/0/9 (correct/incorrect/abstain) in B and 38/0/10 in C and D.
- *Public pilot, 80 claim tasks.* The B pipeline made 9 incorrect answers, all tiny-interval `Max` claims. The C pipeline made 0 incorrect answers and abstained 14 times, 9 of them on those `Max` claims, where the kernel lacks support.

**Failed or inconclusive checks during construction.**

- *Mislabeled template.* The first `root_sum` template mislabeled `−1/3` as TRUE. It was rewritten before any build.
- *Conservation-family sampler.* A first version hung. Generic cubic perturbations of the 1:1 oscillator have no degree-4 truncated integral with a quadratic part independent of H₂. Among the cubics tested, only ε = −1 (Hénon–Heiles) has one, so the generator now uses Hénon–Heiles.
- *Inexact comparison.* An `nsimplify`-based rational comparison in grading and confirmation reported equal large-denominator rationals as unequal. It would have marked correct finite-sum answers wrong. It was replaced by exact comparison and has a regression test.
- *Mechanizable families.* Fixed SymPy pipelines solve 39/48 dev tasks, so four of the eight families mainly test computational setup.
- *Untested hypotheses.* No model was run, and the hypotheses remain untested.
