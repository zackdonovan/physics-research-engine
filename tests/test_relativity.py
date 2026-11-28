from itertools import product

import pytest
import sympy as sp

from experiments.benchmarks import black_hole, kerr_cases
from physics.relativity import Geometry


def test_flat_polar_coordinates():
    r, phi = sp.symbols("r phi", positive=True)
    geometry = Geometry((r, phi), sp.diag(1, r**2))
    assert geometry.christoffel[0, 1, 1] == -r
    assert geometry.christoffel[1, 0, 1] == 1 / r
    assert geometry.christoffel[1, 1, 0] == 1 / r
    assert geometry.riemann == sp.ImmutableDenseNDimArray([0] * 16, (2,) * 4)
    assert geometry.kretschmann == 0


def test_unit_sphere_curvature_and_bianchi_identity():
    theta, phi = sp.symbols("theta phi", real=True)
    geometry = Geometry((theta, phi), sp.diag(1, sp.sin(theta)**2))
    def reduce_trig(expr):
        return sp.simplify(sp.expand_trig(expr.rewrite(sp.sin)))

    assert reduce_trig(geometry.riemann[0, 1, 0, 1] - sp.sin(theta)**2) == 0
    assert (geometry.ricci - geometry.metric).applyfunc(reduce_trig) == sp.zeros(2)
    assert geometry.scalar == 2
    assert geometry.ricci_squared == 2
    assert geometry.kretschmann == 4
    assert geometry.einstein == sp.zeros(2)
    for a, b, c, d in product(range(2), repeat=4):
        assert sp.simplify(geometry.riemann[a, b, c, d]
                           + geometry.riemann[a, c, d, b]
                           + geometry.riemann[a, d, b, c]) == 0


def test_non_diagonal_three_dimensional_metric():
    x, y, z = sp.symbols("x y z", real=True)
    # Pullback of a unit sphere times a line by (theta, phi, z) = (x, y+z, z).
    s = sp.sin(x)**2
    geometry = Geometry((x, y, z), [[1, 0, 0], [0, s, s], [0, s, 1 + s]])
    assert geometry.scalar == 2
    assert geometry.ricci_squared == 2
    assert geometry.kretschmann == 4
    assert geometry.einstein == sp.diag(0, 0, -1)
    point = {x: sp.pi / 3, y: 0, z: 0}
    local = geometry.curvature_at(point)
    for index in product(range(3), repeat=4):
        assert sp.simplify(local.riemann[index] - geometry.riemann[index].subs(point)) == 0


def test_schwarzschild_vacuum_and_kretschmann():
    geometry, mass, _ = black_hole()
    r = geometry.coordinates[1]
    assert geometry.ricci == sp.zeros(4)
    assert geometry.einstein == sp.zeros(4)
    assert geometry.scalar == geometry.ricci_squared == 0
    assert sp.simplify(geometry.kretschmann - 48 * mass**2 / r**6) == 0


def test_kerr_exact_exterior_points():
    for geometry, expected in kerr_cases():
        assert geometry.ricci == sp.zeros(4)
        assert geometry.einstein == sp.zeros(4)
        assert geometry.kretschmann == expected


def test_kerr_nonrotating_limit():
    kerr, mass, spin = black_hole(rotating=True)
    schwarzschild, other_mass, _ = black_hole()
    substitution = dict(zip(kerr.coordinates, schwarzschild.coordinates))
    substitution.update({spin: 0, mass: other_mass})
    assert (kerr.metric.subs(substitution) - schwarzschild.metric).applyfunc(sp.simplify) == sp.zeros(4)


def test_rejects_nonsymmetric_metric():
    x, y = sp.symbols("x y")
    with pytest.raises(ValueError, match="symmetric"):
        Geometry((x, y), [[1, 0], [1, 1]])
