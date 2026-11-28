"""Run with python -m experiments.benchmarks [--kerr]."""

import argparse

import numpy as np
import sympy as sp

from physics.mechanics import Hamiltonian
from physics.relativity import Geometry


def oscillator():
    x, p = sp.symbols("x p", real=True)
    return Hamiltonian((p**2 + x**2) / 2, (x,), (p,))


def kepler():
    x, y, px, py = sp.symbols("x y px py", real=True)
    radius = sp.sqrt(x**2 + y**2)
    system = Hamiltonian((px**2 + py**2) / 2 - 1 / radius, (x, y), (px, py))
    angular = x * py - y * px
    runge_lenz = (py * angular - x / radius, -px * angular - y / radius)
    return system, angular, runge_lenz


def convergence(system, initial, times, exact):
    """Maximum Euclidean phase-space error on a common sampling grid."""
    tolerances = (1e-5, 1e-7, 1e-9)
    errors = []
    for tolerance in tolerances:
        states = system.trajectory(initial, times, rtol=tolerance, atol=tolerance / 100)
        errors.append(float(np.max(np.linalg.norm(states - exact, axis=1))))
    return dict(zip(tolerances, errors))


def mechanics_results():
    times = np.linspace(0, 4 * np.pi, 257)
    harmonic = oscillator()
    orbit, angular, runge_lenz = kepler()
    # Exact ellipse with a = 1, e = 0.5, GM = 1 and unit particle mass.
    eccentricity = 0.5
    anomaly = times.copy()
    for _ in range(8):
        anomaly -= (
            (anomaly - eccentricity * np.sin(anomaly) - times)
            / (1 - eccentricity * np.cos(anomaly))
        )
    assert np.max(np.abs(anomaly - eccentricity * np.sin(anomaly) - times)) < 1e-13
    sine, cosine = np.sin(anomaly), np.cos(anomaly)
    minor_axis = np.sqrt(1 - eccentricity**2)
    radius = 1 - eccentricity * cosine
    exact = np.column_stack((
        cosine - eccentricity, minor_axis * sine, -sine / radius,
        minor_axis * cosine / radius,
    ))
    states = orbit.trajectory(exact[0], times, rtol=1e-11, atol=1e-13)
    x, y, px, py = states.T
    energy = (px**2 + py**2) / 2 - 1 / np.hypot(x, y)
    momentum = x * py - y * px
    return {
        "oscillator_error": convergence(
            harmonic, [1, 0], times, np.column_stack((np.cos(times), -np.sin(times)))
        ),
        "kepler_error": convergence(orbit, exact[0], times, exact),
        "kepler_energy_drift": float(np.max(np.abs(energy + 0.5))),
        "kepler_angular_momentum_drift": float(np.max(np.abs(momentum - minor_axis))),
        "kepler_integrability": orbit.integrability((orbit.energy, angular)),
        "runge_lenz_residuals": tuple(map(orbit.conservation_residual, runge_lenz)),
    }


def black_hole(*, rotating=False):
    t, r, theta, phi = sp.symbols("t r theta phi", real=True)
    mass = sp.Symbol("M", positive=True)
    coords = (t, r, theta, phi)
    sin2 = sp.sin(theta)**2
    if not rotating:
        f = 1 - 2 * mass / r
        return Geometry(coords, sp.diag(-f, 1 / f, r**2, r**2 * sin2)), mass, sp.S.Zero
    spin = sp.Symbol("a", real=True)
    sigma = r**2 + spin**2 * sp.cos(theta)**2
    delta = r**2 - 2 * mass * r + spin**2
    cross = -2 * mass * spin * r * sin2 / sigma
    metric = [
        [-(1 - 2 * mass * r / sigma), 0, 0, cross],
        [0, sigma / delta, 0, 0],
        [0, 0, sigma, 0],
        [cross, 0, 0, (r**2 + spin**2 + 2 * mass * r * spin**2 * sin2 / sigma) * sin2],
    ]
    return Geometry(coords, metric), mass, spin


def kerr_expected(r, theta, mass, spin):
    z = spin * sp.cos(theta)
    return 48 * mass**2 * (r**6 - 15*r**4*z**2 + 15*r**2*z**4 - z**6) / (r**2 + z**2)**6


def kerr_cases():
    geometry, mass, spin = black_hole(rotating=True)
    for a, radius, theta in [(sp.Rational(1, 2), 4, sp.pi / 2),
                             (sp.Rational(3, 4), 3, sp.pi / 3)]:
        metric = geometry.metric.subs({mass: 1, spin: a})
        specialized = Geometry(geometry.coordinates, metric)
        point = dict(zip(geometry.coordinates, (0, radius, theta, 0)))
        yield specialized.curvature_at(point), kerr_expected(radius, theta, 1, a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kerr", action="store_true", help="include exact Kerr point checks")
    args = parser.parse_args()
    for name, result in mechanics_results().items():
        print(name, result)
    geometry, _, _ = black_hole()
    print("Schwarzschild Ricci", geometry.ricci)
    print("Schwarzschild Kretschmann", geometry.kretschmann)
    if args.kerr:
        for i, (geometry, expected) in enumerate(kerr_cases(), 1):
            print(f"Kerr point {i} Ricci", geometry.ricci)
            print(f"Kerr point {i} Kretschmann residual", geometry.kretschmann - expected)


if __name__ == "__main__":
    main()
