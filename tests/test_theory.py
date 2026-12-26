import sympy as sp

from arbofit.mechanistic import theory


def test_next_generation_eigenvalue_equals_closed_form():
    assert sp.simplify(theory.symbolic_r0() - theory.R0_CLOSED_FORM) == 0


def test_disease_free_equilibrium_changes_stability_exactly_at_r0_equal_one():
    rows = theory.threshold_check()
    assert len(rows) > 20
    assert all((r["R0"] > 1) == (r["spectral_abscissa"] > 0) for r in rows)


def test_sensitivity_indices_of_the_ross_macdonald_structure():
    idx = theory.sensitivity_indices()
    assert idx["a"] == 1 and idx["m"] == sp.Rational(1, 2) and idx["gamma"] == -sp.Rational(1, 2)
