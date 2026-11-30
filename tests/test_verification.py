import numpy as np
import sympy as sp

from experiments.integral_discovery import (PHASE, exact_integrals, henon_heiles,
                                            numeric_null_count, X, Y, PX, PY)
from verification.baselines import expert_check, float_check, simplify_zero
from verification.interval import certified_nonzero, enclose
from verification.kernel import (Claim, PROVED, REFUTED, SUPPORTED, residual_bound_on_box,
                                 verify)

x, y = sp.symbols("x y", real=True)
R = sp.Rational


def _recheck_witness(claim, verdict):
    point = {s: sp.Rational(verdict.witness["point"][s.name]) for s in claim.domain}
    for s, value in point.items():
        lo, hi = map(sp.Rational, claim.domain[s])
        assert lo < value < hi
    assert certified_nonzero(claim.difference(), point) is not None
    return point


def test_interval_enclosure_rejects_undefined_points():
    assert enclose(sp.log(x), {x: R(-1)}) is None
    assert enclose(sp.sqrt(x), {x: R(-1, 3)}) is None
    value = enclose(sp.sin(x) ** 2 + sp.cos(x) ** 2 - 1, {x: R(7, 3)}, 256)
    assert value.a <= 0 <= value.b and value.b - value.a < 1e-70


def test_proves_trig_identities_with_rational_phase_offsets():
    a = 2 * x - y + R(3, 2)
    for lhs, rhs in [(sp.sin(3 * a), 3 * sp.sin(a) - 4 * sp.sin(a) ** 3),
                     (sp.sin(a) / (1 + sp.cos(a)), (1 - sp.cos(a)) / sp.sin(a)),
                     (sp.cos(a) ** 4 - sp.sin(a) ** 4, sp.cos(2 * a))]:
        verdict = verify(Claim(lhs, rhs, {x: (-5, 5), y: (-5, 5)}))
        assert verdict.status == PROVED, (lhs, verdict)


def test_integer_phase_offsets_are_related():
    domain = {x: (-5, 5), y: (-5, 5)}
    b = x + y + 1
    assert verify(Claim(sp.sin(3 * b), 3 * sp.sin(b) - 4 * sp.sin(b) ** 3, domain)).status == PROVED
    assert verify(Claim(sp.cos(2 * x + 2), 2 * sp.cos(x + 1) ** 2, domain)).status == REFUTED


def test_branch_error_is_refuted_with_checked_witness():
    claim = Claim(sp.sqrt(x**2), x, {x: (-5, 5)})
    verdict = verify(claim)
    assert verdict.status == REFUTED
    assert _recheck_witness(claim, verdict)[x] < 0
    assert verify(Claim(sp.sqrt(x**2), x, {x: (R(1, 10), 5)})).status == PROVED


def test_regional_failure_found_by_branch_locus_search():
    centre, width = R(1234, 1009), R(1, 10**5)
    g = (x - centre) ** 2 - width**2
    claim = Claim(sp.Abs(g), g, {x: (-5, 5)})
    assert float_check(claim)  # baseline sampling misses the 2e-5 wide region
    verdict = verify(claim)
    assert verdict.status == REFUTED
    point = _recheck_witness(claim, verdict)
    assert abs(point[x] - centre) < width


def test_near_identity_constant_refuted_but_accepted_by_relative_tolerance():
    claim = Claim(sp.exp(sp.pi * sp.sqrt(163)), 640320**3 + 744)
    assert expert_check(claim)
    assert verify(claim).status == REFUTED


def test_nested_radical_proved_by_minimal_polynomial():
    claim = Claim(sp.sqrt(2 + sp.sqrt(3)), (sp.sqrt(6) + sp.sqrt(2)) / 2)
    verdict = verify(claim)
    assert verdict.status == PROVED and verdict.method == "minimal-polynomial"


def test_unprovable_true_identity_is_supported_not_proved():
    claim = Claim(sp.atan(x) + sp.atan(1 / x), sp.pi / 2, {x: (R(1, 10), 5)})
    assert verify(claim).status == SUPPORTED
    assert not simplify_zero(claim)


def test_exact_polynomial_integral_counts():
    assert exact_integrals(-1, 4)["dimension"] == 2  # 1 and H only
    separable = exact_integrals(1, 4)
    assert separable["dimension"] == 3
    system = henon_heiles(1)
    u, pu = X + Y, PX + PY
    integral = (pu**2 + u**2) / 4 + u**3 / 6
    assert system.conservation_residual(integral) == 0


def test_numeric_svd_reports_spurious_integral_at_small_radius():
    assert numeric_null_count(-1, 4, 0.3, tol=1e-6)["count"] == 2
    assert numeric_null_count(-1, 4, 0.01, tol=1e-6)["count"] == 3


def test_box_residual_bound_dominates_samples():
    p = 3 * X**2 * Y - R(1, 7) * PX * PY**4 + X
    bound = residual_bound_on_box(p, PHASE, R(1, 2))
    f = sp.lambdify(PHASE, p, "numpy")
    rng = np.random.default_rng(0)
    samples = rng.uniform(-0.5, 0.5, size=(1000, 4))
    assert np.max(np.abs(f(*samples.T))) <= float(bound)


def test_vacuous_claim_is_not_refuted():
    # Neither side is real on the box, so the claim holds vacuously.
    claim = Claim(sp.sqrt(x - 6) + 1, sp.sqrt(x - 6), {x: (-5, 5)})
    assert verify(claim).status not in (REFUTED, PROVED)
    assert verify(Claim(sp.log(x) + 1, sp.log(x), {x: (-5, -1)})).status != REFUTED


def test_witness_requires_both_sides_defined():
    claim = Claim(sp.sqrt(x) + 1, sp.sqrt(x), {x: (-5, 5)})
    verdict = verify(claim)
    assert verdict.status == REFUTED
    assert sp.Rational(verdict.witness["point"]["x"]) > 0
    assert verdict.witness["rigorous_interval"]


def test_proof_certificate_includes_checked_cofactors():
    verdict = verify(Claim(sp.sin(x) ** 2 + sp.cos(x) ** 2, 1, {x: (-5, 5)}))
    assert verdict.status == PROVED and verdict.certificate["cofactor_identity_checked"]


def test_committed_integral_certificates_check_independently():
    import json
    from pathlib import Path
    from experiments.integral_certificates import check
    root = Path(__file__).resolve().parents[1] / "research" / "arch-001" / "certificates"
    for name, nullity in (("hh_eps-1_deg4.json", 2), ("hh_eps+1_deg4.json", 3)):
        cert = json.loads((root / name).read_text())
        assert check(cert) and cert["nullity"] == nullity
