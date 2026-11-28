import numpy as np
import pytest
import sympy as sp

from experiments.benchmarks import mechanics_results, oscillator
from physics.mechanics import Hamiltonian


def test_poisson_bracket_and_jacobi():
    system = oscillator()
    (x,), (p,) = system.q, system.p
    bracket = system.bracket
    assert bracket(x, p) == 1
    assert bracket(p, x) == -1
    assert bracket(x, x) == 0
    f, g, h = x**2 * p, p**2, x * p**2
    assert sp.expand(bracket(f, bracket(g, h)) + bracket(g, bracket(h, f))
                     + bracket(h, bracket(f, g))) == 0


def test_integral_independence_and_involution():
    x, y, px, py = sp.symbols("x y px py")
    energy = (px**2 + py**2) / 2
    system = Hamiltonian(energy, (x, y), (px, py))
    assert system.integrability((energy, 2 * energy))["generic_rank"] == 1
    report = system.integrability((px, x * py - y * px))
    assert report == {"conservation": (0, 0), "brackets": (-py,), "generic_rank": 2}
    assert oscillator().integrability((oscillator().energy,))["generic_rank"] == 1


def test_time_dependent_flow_and_parameters():
    q, p, t, mass = sp.symbols("q p t m")
    system = Hamiltonian(p**2 / (2 * mass) + t * q, (q,), (p,), time=t)
    assert system.conservation_residual(p + t**2 / 2) == 0
    with pytest.raises(ValueError, match="autonomous"):
        system.integrability((p,))
    with pytest.raises(ValueError, match="parameters"):
        system.trajectory([0, 0], [0, 1])
    with pytest.raises(ValueError, match="strictly increasing"):
        system.trajectory([0, 0], [0, 0], parameters={mass: 2})
    times = np.linspace(0, 2, 11)
    states = system.trajectory([0, 0], times, parameters={mass: 2})
    np.testing.assert_allclose(
        states, np.column_stack((-times**3 / 12, -times**2 / 2)), atol=1e-10
    )


def test_oscillator_and_kepler_convergence_and_invariants():
    results = mechanics_results()
    for key, bound in (("oscillator_error", 1e-8), ("kepler_error", 3e-7)):
        loose, medium, tight = results[key].values()
        assert tight < bound
        assert loose > 10 * medium > 100 * tight
    assert results["kepler_energy_drift"] < 1e-8
    assert results["kepler_angular_momentum_drift"] < 1e-8
    assert results["runge_lenz_residuals"] == (0, 0)
    assert results["kepler_integrability"] == {
        "conservation": (0, 0), "brackets": (0,), "generic_rank": 2,
    }


def test_piecewise_independence_with_disjoint_support_is_inconclusive():
    u, v, pu, pv = sp.symbols("u v pu pv", real=True)
    system = Hamiltonian(u, (u, v), (pu, pv))
    bump = sp.exp(-1 / u**2)
    f = sp.Piecewise((bump, u > 0), (0, True))
    g = sp.Piecewise((v * bump, u < 0), (0, True))
    assert system.integrability((f, g)) == {
        "conservation": (0, 0), "brackets": (0,), "generic_rank": None,
    }


@pytest.mark.parametrize("invalid_key", ["p", "m", "t", "q", "p**2", "unknown"])
def test_trajectory_rejects_invalid_parameter_keys(invalid_key):
    q, p, t, m = sp.symbols("q p t m")
    system = Hamiltonian(p**2 / (2 * m), (q,), (p,), time=t)
    keys = {"t": t, "q": q, "p**2": p**2, "unknown": sp.Symbol("unknown")}
    with pytest.raises(ValueError, match="parameter"):
        system.trajectory([0, 1], [0, 1], parameters={m: 1, keys.get(invalid_key, invalid_key): 0})


@pytest.mark.parametrize("value", [sp.oo, sp.nan, sp.I, float("-inf"), "2"])
def test_trajectory_requires_finite_real_numeric_parameters(value):
    q, p, m = sp.symbols("q p m")
    system = Hamiltonian(m * p**2 / 2, (q,), (p,))
    with pytest.raises(ValueError, match="finite real"):
        system.trajectory([0, 1], [0, 1], parameters={m: value})


@pytest.mark.parametrize("variable", ["q", "p", "t", "unknown"])
def test_trajectory_rejects_symbolic_parameter_values(variable):
    q, p, t, m, unknown = sp.symbols("q p t m unknown")
    system = Hamiltonian(m * p**2 / 2, (q,), (p,), time=t)
    values = {"q": q, "p": p, "t": t, "unknown": unknown}
    with pytest.raises(ValueError, match="finite real"):
        system.trajectory([0, 1], [0, 1], parameters={m: 2 + values[variable]})


def test_trajectory_accepts_exact_numeric_parameter():
    q, p, m = sp.symbols("q p m")
    system = Hamiltonian(p**2 / (2 * m), (q,), (p,))
    states = system.trajectory([0, 1], [0, 1], parameters={m: sp.Rational(3, 2)})
    np.testing.assert_allclose(states[-1], [2 / 3, 1], atol=1e-12)
