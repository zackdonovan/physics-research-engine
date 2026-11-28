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
