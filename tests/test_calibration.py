"""The fit: that it is reproducible, that it starts where the study says it may, and that it
reports its own convergence.
"""

from __future__ import annotations

import numpy as np
import pytest

from arbofit.mechanistic import calibration as cal


def test_the_same_seed_gives_the_same_chain(study):
    """Two fits of the same study with the same seed must agree to the last bit.

    emcee takes its proposals from numpy's global random state by default, which is seeded from
    the operating system, so this does not come for free: the sampler is seeded explicitly. A tool
    whose answer moves between runs cannot be used to check anyone's work, including its own.
    """
    model = study.calibration()
    args = dict(n_walkers=16, n_steps=120, burn=0.5, thin=5)
    first = model.sample(seed=3, **args).draws
    second = model.sample(seed=3, **args).draws
    assert np.array_equal(first, second)


def test_a_different_seed_gives_a_different_chain(study):
    model = study.calibration()
    args = dict(n_walkers=16, n_steps=120, burn=0.5, thin=5)
    assert not np.array_equal(model.sample(seed=3, **args).draws, model.sample(seed=4, **args).draws)


def test_the_walkers_start_inside_the_study_s_own_control_window(study):
    """The control window belongs to the study, and the sampler has to read it from there.

    It used to be written into the sampler, which worked for the one study the model was built
    for and failed here: a maximum-likelihood control midpoint outside that window pulled every
    walker onto the same number, the starting cloud lost a dimension, and emcee refused to run.
    """
    from dataclasses import replace  # noqa: PLC0415

    model = study.calibration()
    lo, hi = model.priors.tc_bounds
    start_lo, start_hi = model._tc_start_window()
    assert lo < start_lo < start_hi < hi

    odd = replace(model, priors=replace(model.priors, tc_bounds=(10.0, 40.0)))
    odd_lo, odd_hi = odd._tc_start_window()
    assert 10.0 < odd_lo < odd_hi < 40.0
    draws = odd.sample(n_walkers=16, n_steps=60, burn=0.5, thin=2, seed=1).draws
    assert np.all((draws[:, 3] >= 10.0) & (draws[:, 3] <= 40.0))


def test_the_likelihood_rejects_a_parameter_vector_that_overflows(study):
    """Walkers reach values that infect more people than exist; those draws must simply die."""
    model = study.calibration()
    absurd = np.array([np.log(39.0), np.log(40.0), 3.0, 120.0, np.log(18.0), 23.5, 16.0])
    assert model.log_posterior(absurd) == -np.inf


def test_the_model_is_the_one_the_generator_used(study, truth):
    """The expected reports at the truth have to sit near the data the generator wrote.

    This is the end-to-end check of the mechanism: forcing, integrator, delay kernel and
    observation model together. It compares the model's expectation at the generating parameters
    with the counts that came out of it, which should agree to within the noise that was added.
    """
    model = study.calibration()
    p = np.array(
        [
            np.log(truth["rt_max"]),
            np.log(truth["phi"]),
            np.log(truth["theta"] / (1 - truth["theta"])),
            truth["tc"],
            np.log(truth["k"]),
            truth["delay_mean"],
            truth["delay_sd"],
        ]
    )
    expected = model.expected_reports(p)[0]
    observed = model.observed
    assert expected.sum() == pytest.approx(observed.sum(), rel=0.25)
    # Week to week the reports are negative-binomial around the expectation, so the correlation
    # is limited by the noise that was added rather than by the model.
    assert np.corrcoef(expected, observed)[0, 1] > 0.85
    assert int(np.argmax(expected)) == pytest.approx(int(np.argmax(observed)), abs=2)


def test_an_unconverged_fit_is_reported_as_such(study):
    """A hundred steps cannot converge, and the diagnostics have to admit it."""
    diag = study.calibration().sample(n_walkers=16, n_steps=100, burn=0.5, thin=2, seed=1).diagnostics()
    assert diag["rhat_max"] > 1.01 or diag["ess_bulk_min"] < 400


def test_priors_can_be_replaced_per_study():
    """Nothing about one place may be baked into the defaults."""
    assert cal.Priors().tc_bounds is None
    tight = cal.Priors(log_rt_max=(0.0, 0.2), tc_bounds=(30.0, 60.0))
    assert tight.tc_bounds == (30.0, 60.0)
    assert tight.log_phi == cal.Priors().log_phi
