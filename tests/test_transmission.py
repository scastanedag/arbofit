"""The deterministic model: identities that have to hold whatever data are fed in."""

from __future__ import annotations

import numpy as np
import pytest

from arbofit.mechanistic import thermal
from arbofit.mechanistic import transmission as tm


def test_rt_equals_rt_max_at_the_thermal_optimum():
    """R_T,max is defined as R_T at the optimum, so the two must agree to machine precision.

    This is the identity that gives the fitted parameter its meaning. If it broke, every
    transmission potential the tool reports would be on an arbitrary scale.
    """
    a, b, c, pdr, mu, K = tm.vector_traits(thermal.T_OPT)
    m = tm.m0_from_rtmax(4.0) * K / tm.K_MAX
    assert np.isclose(tm.type_reproduction_number(thermal.T_OPT, m), 4.0)


def test_no_importation_means_no_infection(season):
    quiet = tm.Season(temperature=season.T, imports=np.zeros(season.n_days), population=season.population)
    sim = quiet.simulate(5.0, 10.0, 0.5, 120.0)
    assert sim["infection_onsets"].sum() < 1e-9


def test_states_stay_non_negative_and_control_reduces_burden(season):
    free = season.simulate(4.8, 10.0, 0.0, 120.0)
    controlled = season.simulate(4.8, 10.0, 0.7, 120.0)
    assert np.all(free["states"] >= 0)
    assert controlled["reported_onsets"].sum() < free["reported_onsets"].sum()


def test_delay_kernel_is_a_monotone_cdf():
    W = tm.delay_kernel(20.0, 10.0, np.array([50.5, 100.5, 200.5]), n_days=245)
    assert np.all((W >= 0) & (W <= 1))
    assert np.all(np.diff(W, axis=0) >= -1e-12)


def test_delay_kernel_width_follows_the_season(season):
    """The kernel has one column per day of the season, so a shorter season gives a smaller matrix.

    The season length used to be a module constant fixed to one study. It is an argument now, and
    this is the test that keeps it that way.
    """
    assert tm.delay_kernel(20.0, 10.0, np.array([100.5]), n_days=120).shape == (1, 120)
    assert tm.delay_kernel(20.0, 10.0, np.array([100.5]), n_days=season.n_days).shape == (1, season.n_days)


def test_a_season_cannot_be_built_without_a_place():
    """Two positional arguments with no defaults: a season of nowhere is not a thing."""
    with pytest.raises(TypeError):
        tm.Season()


def test_warming_raises_the_season_while_it_is_below_the_optimum(season):
    """Below the optimum, a warmer season transmits more. Above it, the curve turns over."""
    cool = tm.Season(temperature=season.T - 4.0, imports=season.imports, population=season.population)
    warm = tm.Season(temperature=season.T - 2.0, imports=season.imports, population=season.population)
    args = (4.0, 10.0, 0.0, 300.0)
    assert warm.simulate(*args)["infection_onsets"].sum() > cool.simulate(*args)["infection_onsets"].sum()
