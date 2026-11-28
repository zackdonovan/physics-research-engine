"""Coordinate-basis curvature with the Levi-Civita connection."""

from functools import cached_property, lru_cache
from itertools import product

import sympy as sp


class Geometry:
    """Symbolic curvature on a patch where the metric is smooth and invertible."""

    def __init__(self, coordinates, metric, *, simplify=sp.simplify):
        self.coordinates = tuple(coordinates)
        self.indices = range(len(self.coordinates))
        self.metric = sp.ImmutableMatrix(metric)
        self.simplify = simplify
        n = len(self.indices)
        if (
            not n or len(set(self.coordinates)) != n
            or not all(isinstance(x, sp.Symbol) for x in self.coordinates)
        ):
            raise ValueError("coordinates must be nonempty and distinct symbols")
        if self.metric.shape != (n, n) or any(
            sp.simplify(value) != 0 for value in self.metric - self.metric.T
        ):
            raise ValueError("metric must be symmetric and match the coordinates")

    @cached_property
    def inverse(self):
        return self.metric.inv().applyfunc(self.simplify)

    @cached_property
    def christoffel(self):
        """Return Gamma^a_bc indexed by [a,b,c]."""
        @lru_cache(maxsize=None)
        def component(a, b, c):
            return self.simplify(sum(
                self.inverse[a, d] * (
                    sp.diff(self.metric[d, c], self.coordinates[b])
                    + sp.diff(self.metric[d, b], self.coordinates[c])
                    - sp.diff(self.metric[b, c], self.coordinates[d])
                ) for d in self.indices
            ) / 2)

        return self._tensor(3, lambda a, b, c: component(a, min(b, c), max(b, c)))

    @cached_property
    def riemann(self):
        """Return R^a_bcd = d_c Gamma^a_db - d_d Gamma^a_cb + Gamma Gamma."""
        gamma = self.christoffel

        @lru_cache(maxsize=None)
        def component(a, b, c, d):
            return self.simplify(
                sp.diff(gamma[a, d, b], self.coordinates[c])
                - sp.diff(gamma[a, c, b], self.coordinates[d])
                + sum(
                    gamma[a, c, e] * gamma[e, d, b]
                    - gamma[a, d, e] * gamma[e, c, b] for e in self.indices
                )
            )

        def antisymmetric(a, b, c, d):
            if c == d:
                return sp.S.Zero
            if c < d:
                return component(a, b, c, d)
            return -component(a, b, d, c)

        return self._tensor(4, antisymmetric)

    @cached_property
    def ricci(self):
        """Return R_bd = R^a_bad."""
        return sp.ImmutableMatrix(len(self.indices), len(self.indices), lambda b, d:
            self.simplify(sum(self.riemann[a, b, a, d] for a in self.indices))
        )

    @cached_property
    def scalar(self):
        return self.simplify(sp.trace(self.inverse * self.ricci))

    @cached_property
    def einstein(self):
        return (self.ricci - self.metric * self.scalar / 2).applyfunc(self.simplify)

    @cached_property
    def ricci_squared(self):
        mixed = self.inverse * self.ricci
        return self.simplify(sp.trace(mixed * mixed))

    @cached_property
    def kretschmann(self):
        """Contract R_abcd R^abcd, raising one index at a time."""
        covariant = self._change_index(self.riemann, self.metric, 0)
        raised = self.riemann
        for axis in (1, 2, 3):
            raised = self._change_index(raised, self.inverse, axis)
        return self.simplify(sum(
            covariant[index] * raised[index] for index in product(self.indices, repeat=4)
        ))

    def curvature_at(self, point):
        """Return a snapshot of tensors at a point using the metric's second-order jet."""
        if set(point) != set(self.coordinates):
            raise ValueError("supply a value for every coordinate")
        values = tuple(sp.sympify(point[x]) for x in self.coordinates)
        if any(v.free_symbols.intersection(self.coordinates) for v in values):
            raise ValueError("point values must be independent of the coordinates")
        origin = dict.fromkeys(self.coordinates, 0)

        def evaluate(expr):
            return self.simplify(expr.subs(point, simultaneous=True))

        def jet(expr):
            linear = sum(x * evaluate(sp.diff(expr, x)) for x in self.coordinates)
            quadratic = sum(
                x * y * evaluate(sp.diff(expr, x, y)) / 2
                for x, y in product(self.coordinates, repeat=2)
            )
            return evaluate(expr) + linear + quadratic

        # Truncate each stage after differentiation at the required order.
        local_metric = self.metric.applyfunc(jet)
        local = Geometry(self.coordinates, local_metric, simplify=self.simplify)
        # First derivatives of the inverse follow from d(g^-1) = -g^-1 dg g^-1.
        inverse = local_metric.subs(origin).inv()
        local.__dict__["inverse"] = inverse - inverse * sum(
            (x * local_metric.diff(x).subs(origin) for x in self.coordinates),
            sp.zeros(len(self.indices)),
        ) * inverse

        def connection_jet(expr):
            return expr.subs(origin) + sum(
                x * sp.diff(expr, x).subs(origin) for x in self.coordinates
            )

        local.simplify = connection_jet
        gamma = local.christoffel
        local.simplify = lambda expr: self.simplify(expr.subs(origin))
        result = Geometry(self.coordinates, local_metric.subs(origin), simplify=self.simplify)
        result.__dict__.update(
            christoffel=self._tensor(3, lambda *index: gamma[index].subs(origin)),
            riemann=local.riemann,
        )
        return result

    def _tensor(self, rank, component):
        shape = (len(self.indices),) * rank
        return sp.ImmutableDenseNDimArray([
            component(*index) for index in product(self.indices, repeat=rank)
        ], shape)

    def _change_index(self, tensor, matrix, axis):
        return self._tensor(4, lambda *index: self.simplify(sum(
            matrix[index[axis], j] * tensor[index[:axis] + (j,) + index[axis + 1:]]
            for j in self.indices
        )))
