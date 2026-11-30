# Physics Research Engine

A reproducible starting point for theoretical physics research through analytical reasoning, symbolic mathematics, numerical experiments, and independent verification.

## Reproduce

From the repository root with Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m experiments.benchmarks --kerr
```

The test suite includes Kerr. The experiment command also prints the numerical errors and symbolic residuals. Omit `--kerr` to print only the mechanics and Schwarzschild results.

## Hamiltonian mechanics

`Hamiltonian(H, q, p, time=None)` uses canonical phase order `(*q, *p)` and the bracket `{F,G} = Σ(F_q G_p − F_p G_q)`. The conservation residual is `∂F/∂t + {F,H}`. Specify the time symbol for explicitly time-dependent expressions. The Liouville diagnostic reports residuals, pairwise brackets and the generic symbolic Jacobian rank for a supplied set of autonomous integrals. A rank of `None` means the diagnostic is inconclusive for Piecewise integrals or Jacobians. Interpret a numeric rank on the regular phase-space domain with any parameter restrictions applied.

```python
import sympy as sp
from physics.mechanics import Hamiltonian

x, p = sp.symbols("x p", real=True)
H = (x**2 + p**2) / 2
oscillator = Hamiltonian(H, (x,), (p,))
assert oscillator.conservation_residual(H) == 0
states = oscillator.trajectory([1, 0], [0, 0.5, 1])
```

Trajectories use adaptive DOP853. Supply each Hamiltonian parameter by its SymPy symbol with a finite real numeric value. Phase and time symbols are excluded from the parameter mapping. The solver is intended for finite-time accuracy checks. Long-time studies requiring symplectic integration need a separate method.

## General relativity

`Geometry(coordinates, metric)` accepts a symmetric covariant metric matrix of any dimension on a smooth, nonsingular coordinate patch. Attributes include `christoffel`, `riemann`, `ricci`, `einstein`, `scalar`, `ricci_squared` and `kretschmann`. The convention is

```text
R^a_bcd = ∂_c Γ^a_db − ∂_d Γ^a_cb + Γ^a_ce Γ^e_db − Γ^a_de Γ^e_cb
R_bd = R^a_bad
G_ab = R_ab − g_ab R/2
```

Array indexing follows the displayed index order. Use exact SymPy values for exact comparisons. Symbolic cost depends on the metric and simplifier. For expensive metrics, `curvature_at` returns a tensor snapshot at a chosen point using the metric and its first and second derivatives there. Use the original geometry for each new point.

```python
import sympy as sp
from physics.relativity import Geometry

theta, phi = sp.symbols("theta phi", real=True)
sphere = Geometry((theta, phi), sp.diag(1, sp.sin(theta)**2))
assert sphere.scalar == 2
assert sphere.kretschmann == 4
```

## Certificate-carrying verification

`verification.kernel.verify(Claim(lhs, rhs, domain))` checks an equation on an open rational box and returns a typed verdict instead of a boolean. `PROVED` carries an algebraic certificate. The certificate comes from a Gröbner reduction after atoms are replaced by symbols with valid relations, or from a minimal polynomial for closed-form algebraic numbers. `REFUTED` carries an exact rational witness inside the domain and an outward-rounded interval excluding zero. `SUPPORTED` means high-precision numerical agreement without a proof. `UNDECIDED` and `INCONSISTENT` are reported, not resolved. The falsification search samples random points, points near each face of the box, and both sides of branch loci (arguments of `Abs`, roots and logarithms, and denominators inside functions).

```python
import sympy as sp
from verification.kernel import Claim, verify

x = sp.Symbol("x", real=True)
verdict = verify(Claim(sp.sqrt(x**2), x, {x: (-5, 5)}))
assert verdict.status == "REFUTED"   # verdict.witness holds the rational point
```

`python -m experiments.verifier_benchmark` compares the kernel with four two-valued baselines on a labeled corpus. `python -m experiments.integral_discovery` compares exact and numerical discovery of polynomial first integrals for generalized Hénon–Heiles systems. See [research/arch-001/REPORT.md](research/arch-001/REPORT.md).

## Validation scope

| Benchmark | Comparison |
| --- | --- |
| Harmonic oscillator | Exact phase-space trajectory over two periods and tolerance refinement |
| Planar Kepler | Eccentric ellipse, energy and angular momentum drift, involution and rank of Hamiltonian and angular momentum, and conserved Runge–Lenz components |
| Schwarzschild | Symbolic vacuum tensors and Kretschmann scalar `48 M²/r⁶` on the exterior patch |
| Kerr | Exact Ricci and Kretschmann checks at two exterior points, including one off the equator, plus the symbolic zero-spin metric limit |

See [RESEARCH_LOG.md](RESEARCH_LOG.md) for observations, limitations, and reference formulas.
