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
