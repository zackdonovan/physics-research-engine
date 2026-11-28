"""Hamiltonian dynamics in canonical coordinates ordered as (q, p)."""

import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp


class Hamiltonian:
    def __init__(self, energy, q, p, *, time=None):
        self.q, self.p = tuple(q), tuple(p)
        self.phase = self.q + self.p
        if (
            not self.q or len(self.q) != len(self.p)
            or not all(isinstance(var, sp.Symbol) for var in self.phase)
            or len(set(self.phase)) != len(self.phase)
        ):
            raise ValueError("q and p must be equally sized, nonempty and distinct symbols")
        if time is not None and (not isinstance(time, sp.Symbol) or time in self.phase):
            raise ValueError("time must be a separate symbol")
        self.energy = sp.sympify(energy)
        self.time = time

    def bracket(self, f, g):
        return sp.simplify(sum(
            sp.diff(f, q) * sp.diff(g, p) - sp.diff(f, p) * sp.diff(g, q)
            for q, p in zip(self.q, self.p)
        ))

    def conservation_residual(self, observable):
        """Return dF/dt along Hamiltonian flow, including explicit time dependence."""
        explicit = 0 if self.time is None else sp.diff(observable, self.time)
        return sp.simplify(explicit + self.bracket(observable, self.energy))

    def integrability(self, integrals):
        """Report symbolic evidence, with generic_rank=None for Piecewise inputs."""
        if self.time is not None and self.time in self.energy.free_symbols:
            raise ValueError("the Liouville diagnostic requires an autonomous Hamiltonian")
        integrals = tuple(map(sp.sympify, integrals))
        if len(integrals) != len(self.q):
            raise ValueError("supply one candidate integral per degree of freedom")
        if self.time is not None and any(self.time in f.free_symbols for f in integrals):
            raise ValueError("the candidate integrals must be time independent")
        # Entrywise rank cannot establish that Piecewise entries are nonzero
        # on a common regular region.
        generic_rank = None
        if not any(f.has(sp.Piecewise) for f in integrals):
            gradients = sp.Matrix(integrals).jacobian(self.phase)
            if not gradients.has(sp.Piecewise):
                gradients = gradients.applyfunc(sp.simplify)
                if not gradients.has(sp.Piecewise):
                    generic_rank = gradients.rank()
        return {
            "conservation": tuple(map(self.conservation_residual, integrals)),
            "brackets": tuple(
                self.bracket(f, g)
                for i, f in enumerate(integrals) for g in integrals[i + 1:]
            ),
            "generic_rank": generic_rank,
        }

    def trajectory(self, initial, times, *, parameters=None, rtol=1e-9, atol=1e-11):
        """Integrate with DOP853 and return one phase-space row per requested time."""
        times = np.asarray(times, dtype=float)
        initial = np.asarray(initial, dtype=float)
        if (
            times.ndim != 1 or times.size < 2 or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)
        ):
            raise ValueError("times must be finite and strictly increasing")
        if initial.shape != (len(self.phase),) or not np.isfinite(initial).all():
            raise ValueError("initial must contain one finite value per phase variable")
        parameter_symbols = self.energy.free_symbols - {*self.phase, self.time}
        substitutions = {}
        for key, value in ({} if parameters is None else parameters).items():
            if not isinstance(key, sp.Symbol) or key not in parameter_symbols:
                raise ValueError(f"{key!r} is not a Hamiltonian parameter symbol")
            try:
                number = sp.sympify(value, strict=True)
            except sp.SympifyError as exc:
                raise ValueError(f"parameter {key} requires a finite real numeric value") from exc
            if (
                not isinstance(number, sp.Expr) or not number.is_number
                or number.free_symbols or number.is_real is not True
                or number.is_finite is not True
            ):
                raise ValueError(f"parameter {key} requires a finite real numeric value")
            substitutions[key] = number
        if parameter_symbols - substitutions.keys():
            raise ValueError("supply numerical values for all Hamiltonian parameters")
        energy = self.energy.subs(substitutions, simultaneous=True)
        time = self.time if self.time is not None else sp.Dummy("time")
        field = [sp.diff(energy, p) for p in self.p] + [
            -sp.diff(energy, q) for q in self.q
        ]
        evaluate = sp.lambdify((time, *self.phase), field, "numpy", cse=True)

        def rhs(t, state):
            values = np.asarray(evaluate(t, *state))
            if np.iscomplexobj(values) or not np.isfinite(values).all():
                raise ValueError("Hamiltonian vector field must be real and finite")
            return values

        result = solve_ivp(
            rhs, (times[0], times[-1]), initial, t_eval=times,
            method="DOP853", rtol=rtol, atol=atol,
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.y.T
