# ARCH-001 · Certificate-carrying verdicts for AI-driven discovery

## Question

What limits the reliability of a frontier model doing computational physics with tools, and which architectural change measurably improves it?

## Assessment of the current architecture

The repository implements a model-in-the-loop workflow. An agent writes SymPy/SciPy code (`physics/`), checks it with `pytest` and `experiments.benchmarks`, and records conclusions in prose (`RESEARCH_LOG.md`). A second model audits the pull request. The qm-001 branch follows the same pattern for a lattice conservation-law study and uses exact modular minors as rank certificates.

Strengths: exact arithmetic is preferred, conventions are stated, negative results are kept, and qm-001 already uses checkable certificates.

Bottlenecks identified from the repository's own history:

1. **Verification returns untyped booleans, and epistemic status lives only in prose.** A test passes or fails, and the agent then writes "verified" in English. Nothing machine-readable separates an identity proved symbolically, an exact point evaluation, and numerical agreement. AGENTS.md asks for this distinction, but no component enforces it.
2. **Methods leave their domain of validity silently.** The PR #1 audit blocker was an entrywise symbolic rank applied to Piecewise entries, so a valid method was used outside its preconditions. The parameter-substitution blocker was another instance of the same pattern. In both cases the method returned a confident answer instead of "inconclusive".
3. **Falsification is ad hoc.** Tests check the cases the author thought of. No component searches for counterexamples where a claim is structurally most likely to fail.
4. **Review is post hoc and correlated.** The audit is another model reading the same code, so its blind spots overlap the author's. It found real blockers, but only after the fact, and it gives no guarantee.
5. **No generate-and-verify loop.** Discovery happens by hand. Once a loop exists, any verifier false positive is amplified by search volume (quantified below).

Hypothesis H: the dominant failure is not a lack of reasoning ability. It is that verification outcomes are two-valued and uncertified, which conflates proof, evidence and absence of evidence. Replace the boolean tool interface with three-valued verdicts that carry certificates (PROVED with a certificate, REFUTED with a checked witness, SUPPORTED/UNDECIDED otherwise). Then false certifications drop to zero at a bounded cost in decisiveness, and a discovery loop stops reporting false discoveries.

## Intervention

`verification/kernel.py` turns a `Claim(lhs, rhs, domain)` on an open rational box into a typed `Verdict`.

- **PROVED.** A SymPy expansion that respects the box's sign assumptions, followed by algebraization. Each atom becomes a fresh symbol with valid relations: s²+c²−1 for each trig argument, yᵠ−b for rational powers, g·g⁻¹−1 for exponentials, a²−u² for |u| when u is real. The numerator of lhs−rhs must reduce to 0 modulo a Gröbner basis over QQ. Trig arguments are first normalized to integer multiples of fresh generators by a change of variables, and rational phase constants are generalized to a free symbol, which can lose completeness but not soundness. Closed-form algebraic constants use a minimal-polynomial zero test.
- **REFUTED.** An exact rational point inside the box where an outward-rounded mpmath interval enclosure of lhs−rhs excludes zero, at 64 to 512 bits. The candidate points are random points, points near each face of the box, and points on both sides of each *branch locus*. The branch loci are the zero sets of `Abs`, root and logarithm arguments, of `asin` arguments ∓1, and of denominators inside function arguments, located along axis lines.
- **SUPPORTED.** No certificate either way, but every evaluable 512-bit enclosure contains zero with width below 1e-100. This is reported as numerical evidence, never as proof.
- **INCONSISTENT.** Both a proof and a witness were found. This flags a bug in the trusted base. It never occurred.
- **Approximate invariants.** `residual_bound_on_box` gives an exact bound on a polynomial residual over a box. This lets a refuted conservation law be reclassified as "conserved to within a certified bound" instead of being discarded.

Trusted base: SymPy automatic evaluation, `expand` and `groebner`; mpmath interval arithmetic; and monotone `atan`/`asin` enclosures widened by 2^(16−prec).

## Experiment 1 · Labeled claim corpus (`python -m experiments.verifier_benchmark --seed S`)

There are 389 claims per seed: 212 true and 177 false. They fall into 14 true and 12 false families (definitions in `experiments/claim_corpus.py`). Each label was confirmed by a 200-digit evaluation that is independent of every verifier, and none were dropped. The baselines model current agent practice:

- B1 accepts iff `simplify(lhs−rhs)==0`.
- B2 uses numpy at 8 random points with `isclose`, rtol=atol=1e-9.
- B3 is B1 falling back to B2.
- B4 is B1 falling back to 30-digit mpmath at 20 points with relative tolerance 1e-20.
- B5 (added in the audit) is B1 falling back to 60-digit mpmath at 100 random points plus near-face points, with tolerance 1e-45·max(1, |lhs|), skipping points where a side is non-real.
- B6 (added in the audit) is B5's acceptance rule applied to the kernel's own branch-guided candidate points. It has no certificates.

Aggregates over three corpus seeds (20261130, 1, 2):

| Verifier | False certifications /177 | False rejections /212 | Accepted true /212 |
|---|---|---|---|
| B1 simplify | 0, 0, 0 | 27, 27, 26 | 185, 185, 186 |
| B2 float | 46, 46, 40 | 0 | 212 |
| B3 agent | 46, 46, 40 | 0 | 212 |
| B4 expert | 21, 21, 21 | 0 | 212 |
| B5 strong numeric | 20, 19, 20 | 0 | 212 |
| B6 guided numeric | **0, 0, 0** | **0, 0, 0** | **212** |
| **Kernel** | **0, 0, 0** | **0, 0, 0** | 192 PROVED + 20 SUPPORTED |

All 177 false claims were REFUTED with a witness on every seed.

Per-family false certifications on seed 20261130 (full tables in `verifier_benchmark_seed*.txt`):

| False family | n | B2/B3 | B4 | B5 | B6 | Kernel |
|---|---|---|---|---|---|---|
| regional failure (`Abs` region of width 2·10⁻²…2·10⁻⁵) | 20 | 20 | 20 | 20 | 0 | 0 |
| near coefficient (relative error 10⁻⁸…10⁻¹⁵) | 20 | 13 | 0 | 0 | 0 | 0 |
| truncated series presented as exact | 20 | 6 | 0 | 0 | 0 | 0 |
| constant coincidences (π convergents, e^(π√163), e^π−π, √2) | 8 | 5 | 1 | 0 | 0 | 0 |
| truncated relativistic kinetic energy | 1 | 1 | 0 | 0 | 0 | 0 |
| sqrt branch error | 20 | 1 | 0 | 0 | 0 | 0 |
| sign/factor slips, atan/asin branch, conservation and curvature errors | 92 | 0 | 0 | 0 | 0 | 0 |

The kernel's 20 SUPPORTED verdicts are all `atan(p)+atan(1/p)=π/2` on positive boxes, because `atan` atoms have no algebraic relation. B1 rejects those same 20 claims, and also 6–7 multi-angle identities with phase offsets, and it gives no witness for either.

Derived from the aggregate rates (illustrative only, since it depends on the corpus mix): suppose a proposer emits true claims with prior π. At π = 0.01 the precision of accepted claims is 0.037 for B3 and 0.078 for B4, versus 1.0 for the kernel, B1 and B6.

**Ablation of falsification** (`python -m experiments.kernel_ablation`, proof search disabled, false claims only, seed 20261130): structure-guided search refutes 177/177. With 24 random points the count is 157/177, and with 240 random points it is 158/177. The entire gap is the regional family: 20/20 guided, 0/20 at 24 random points, 1/20 at 240. In every other family, exact interval enclosure alone is decisive.

There is a reason guided search is principled and not tuned to this corpus. A nonzero real-analytic lhs−rhs on a connected box vanishes only on a null set, so random rational points refute it almost surely, given enough precision. A claim can fail on only a small region only through non-analytic atoms, and those are syntactically visible as branch loci.

## Experiment 2 · Discovery of polynomial first integrals (`python -m experiments.integral_discovery`)

The system is H_ε = (px²+py²+x²+y²)/2 + x²y + εy³/3, in phase order (x, y, px, py) with the canonical bracket of `physics.mechanics`. ε = −1 is Hénon–Heiles. ε = 1 separates in u = x+y, v = y−x, with integral (p_u²+u²)/4 + u³/6 where p_u = px+py. ε = 6 is the KdV case, with a quartic integral.

**Exact (certified).** The kernel of F ↦ {F,H} on polynomials of degree ≤ d is computed over QQ:

| ε | d ≤ 4: dim (rank/columns) | d ≤ 6: dim (rank/columns) | Interpretation |
|---|---|---|---|
| −1 | 2 (68/70) | 3 (207/210) | only 1, H, H²: no other polynomial integral of degree ≤ 6 |
| 1 | 3 (67/70) | 6 (204/210) | 1, H, I₃ and their products of degree ≤ 6 |
| 6 | 3 (67/70) | 4 (206/210) | 1, H, I₄, H² |

The ε = −1 row is consistent with known non-integrability (Ito; Morales-Ruiz–Ramis). Here it is a direct exact certificate for the bounded-degree polynomial class.

**Numerical (SVD-based conservation-law discovery, as in data-driven pipelines and agents using numpy).** 4000 points uniform in the ball |z| ≤ r, normalized columns of {mⱼ,H}, and a count of relative singular values below the tolerance. There were no spurious directions for r ≥ 0.1 in any case, so numerics are reliable in that regime. Spurious integrals appeared at small radius, and also in the integrable controls:

| ε, d | r = 0.03, tol 1e-6 | r = 0.01, tol 1e-6 | r = 0.01, tol 1e-8 |
|---|---|---|---|
| −1, 4 | 0 | 1 | 0 |
| −1, 6 | 1 | 3 | 1 |
| 1, 6 | 0 | 2 | 0 |
| 6, 6 | 1 | 2 | 0 |

The spurious directions match truncated Birkhoff–Gustavson normal-form integrals. The predicted scaling is a relative residual of about r^(d−1), consistent with spurious counts appearing first at d = 6 and small r.

For each of the 7 rows with a spurious direction, the direction orthogonal to the exact kernel was rationalized and then checked two ways:

- **The agent check** requires relative variation below 1e-6 along a DOP853 trajectory over t ∈ [0, 50]. It **accepted 3 of 7 as discoveries.** These include ε = −1, d = 6, r = 0.01 (variation 3.5e-8) and two KdV-case candidates (3.2e-7 and 1.2e-9).
- **The kernel** **refuted 7 of 7** with exact rational witnesses inside the box. It also attached a certified residual bound, for example sup|{F,H}| ≤ 2.3e-12 on the box against sup|F| ≤ 2.4e-6 for the accepted ε = −1 candidate. Each candidate is therefore recorded as an approximate invariant with a stated bound, not as an integral.

## Audit (second pass, 2026-11-30)

This pass reviewed every verdict path against the stated semantics: equality at every point of the open box where both sides are real and defined. The tables in this report come from the audited code.

### Defects found and fixed

1. **REFUTED was unsound for vacuous or partly defined claims.** The witness search enclosed only the auto-simplified difference. `sqrt(x−6)+1 == sqrt(x−6)` on (−5, 5) has no point where either side is real, so it holds vacuously, yet it was "refuted" because SymPy cancels the difference to 1. A witness now requires separate real enclosures of lhs and rhs, and exact rational membership in the open box (`_inside`). Regression tests: `test_vacuous_claim_is_not_refuted` and `test_witness_requires_both_sides_defined`. The corpus results did not change, because no corpus item was vacuous, which is itself a coverage gap.
2. **Gröbner membership relied on SymPy's reduction.** The proof now also checks the cofactor identity N = Σ qⱼ gⱼ by exact expansion. This removes the division algorithm from the trusted base. What remains trusted is that the computed basis lies in the ideal of the stated relations. An external CAS check is in the handoff.
3. **Proof exceptions crashed verification.** Any exception in proof search now yields no proof, with the error recorded in `evidence`. This costs completeness only.

### Formal guarantees (assuming the trusted base)

- **REFUTED.** At the stated rational point inside the box, both sides are real and defined, and their difference lies in an interval excluding 0. The guarantee is rigorous when `witness["rigorous_interval"]` is true, which means only mpmath.iv operations were used. For `atan`/`asin` it rests on widened endpoint evaluation (`verification/interval.py`): plausible but not proved. All `f_branch_atan` and `f_branch_asin` witnesses are in this weaker class.
- **PROVED.** The difference vanishes wherever all atoms are defined and the together-denominator is nonzero. That set contains every point where both sides are defined, except where SymPy's automatic evaluation has already removed a removable singularity. Trusted: SymPy automatic evaluation and its assumption-gated `expand` rules (`power_base`, `log`, `trig`), plus the claim that the Gröbner basis generates a sub-ideal of the relations. For minimal-polynomial proofs, SymPy's factor selection is trusted. None of this is formally verified.
- **Integral certificates.** These are fully independent. A nonsingular minor plus independent null vectors force rank and nullity, and they are rechecked by `experiments/integral_certificates.py` with Fraction arithmetic and its own bracket implementation. Trust is limited to Python's `fractions` module.
- **SUPPORTED, UNDECIDED and the residual bounds of approximate invariants** carry no formal claim beyond what they state. The box bound Σ|c|r^|m| is an exact inequality.

### Empirical results (no guarantee; depends on the corpus)

All the benchmark rates above, including "0 false certifications", are corpus statistics.

### Benchmark-construction bias

- **The same agent designed the kernel and the corpus.** True families mostly lie inside the algebraizer's coverage. The only true family outside it is atan. The regional false family uses `Abs`, which is exactly what branch-locus search targets. There is no item with Piecewise, Max, special functions, sums, integrals or vacuous domains.
- **Three seeds vary parameters, not families.** Seed variance therefore understates family-choice variance.
- **Labels and refutation are independent methods but share building blocks.** The labels come from generator knowledge plus 200-digit mpmath. The kernel's refutation also uses mpmath, through its interval package.

### Were baselines artificially disadvantaged?

Partly, yes:

- B4's purely relative tolerance is what accepts e^(π√163) = 640320³+744.
- B2's 8 double-precision points are realistic for quick agent checks, but weak.
- The new B5 shows that stronger numerics fix everything except regional failures.
- The new B6, the same numerics on the kernel's guided points, **matches the kernel on every false claim and accepts all 212 true claims**, 20 more than the kernel proves.

So on this corpus the empirical accuracy gain comes from the **falsification strategy**, which is portable to any numerical workflow, **not from certificates**. What certificates add is (a) the distinction between PROVED and SUPPORTED, with B6 asserting the 20 atan identities with the same confidence as everything else, and (b) robustness against near-identities finer than a fixed tolerance. B6 would accept any false claim whose defect is below 10⁻⁴⁵ relative at the sampled points. The corpus contains no such item, so (b) is argued, not measured. ARCH-002 is designed to measure it.

## Negative and inconclusive results

- **A strong numerical workflow with guided sampling (B6) matched the kernel empirically on this corpus.** The certificate layer's measurable benefit here is formal, not statistical. See the audit above.
- **B1 (`simplify==0`) made no false certifications on 1167 claim evaluations.** The kernel's soundness advantage over B1 alone is therefore not demonstrated on this corpus. Its advantages over B1 are: zero false rejections against 26–27, a checked witness for every rejection, 6–7 more identities proved, and explicit SUPPORTED where B1 silently says False. The false certifications come from the numerical fallbacks that agents add after simplify fails.
- The first kernel version did not relate trig arguments with constant offsets. It proved 18, 16 and 14 of 20 multi-angle identities across the three seeds. A first fix handled only non-integer offsets, and integer offsets (e.g. `sin(3x+3y+3)`) still failed. Both are fixed, with regression tests, and the tables above use the fixed kernel.
- The kernel cannot prove identities whose atoms lack algebraic relations (`atan`, `log` with non-positive arguments, `asin`). It returns SUPPORTED for these. A derivative-plus-anchor certificate would cover them but needs exact anchor values, and it is not implemented.
- The trajectory check's acceptance depends on the horizon t_final = 50. Longer runs would reject some of the candidates. Near-integrable quasi-invariants can stay nearly conserved for very long times, so a longer horizon is not a reliable fix.
- The corpus is synthetic. Its family mix is a design choice, not a measured distribution of model errors, which is why results are reported per family. The derived precision figures inherit this limitation.
- **No language model was run.** Per the session's constraint of no additional API charges, the proposer side of the architecture was not evaluated. The measured gains concern the verifier interface that a model would call.

## Next experiment (pre-registered, not run)

Give the same frontier model two tool interfaces, (a) Python with numpy and sympy, and (b) the same plus `verify()` returning typed verdicts. Have it attempt about 50 derivation tasks with hidden ground truth: conservation laws, curvature components, series and limit claims. Primary outcome: the rate of claims the model asserts as established that are false. Secondary outcomes: task completion, and whether the model's final report preserves the verdict levels. The prediction from H is that (b) reduces false assertions roughly in proportion to the numerical-fallback false-certification rates above, at a small completion cost.

## Reproduction

From the repository root with the pinned Python 3.12 environment:

```sh
python -m pytest -q
python -m experiments.verifier_benchmark --seed 20261130   # also --seed 1, --seed 2
python -m experiments.kernel_ablation
python -m experiments.integral_discovery
python -m experiments.integral_certificates --check-only   # independent recheck of certificates/
```

Reference outputs are in this directory. Wall-clock times on an 8-core laptop, run serially: about 1 min per benchmark seed, 8 s for the ablation, and 100 s for integral discovery.
