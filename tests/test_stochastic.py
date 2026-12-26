"""The stochastic model and the projections built on it.

The one property worth more than the rest: a result must not depend on how the work was split
across processes. Projections are expensive enough that people will run them on whatever cores
they have, and a number that moves when you add a worker is a number nobody can check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arbofit.mechanistic import stochastic as st

DRAWS = [(4.8, 10.0, 0.6), (3.9, 8.0, 0.5), (5.6, 12.0, 0.7), (4.2, 9.0, 0.55)]


def test_a_setting_checks_its_own_shape():
    with pytest.raises(ValueError, match="12 monthly means"):
        st.Setting(population=1e6, climatology=(25.0,) * 11)
    with pytest.raises(ValueError, match="52 weights"):
        st.Setting(population=1e6, climatology=(25.0,) * 12, weekly_imports=(1.0,) * 10)
    with pytest.raises(ValueError, match="population"):
        st.Setting(population=0, climatology=(25.0,) * 12)


def test_tau_leap_without_introductions_stays_disease_free(setting):
    dates = pd.date_range("2027-01-01", "2027-12-31", freq="D")
    fc = st.forcing(dates, setting)
    res = st.simulate_season(fc, 4.8, 10.0, 0.6, np.zeros(len(dates)), seed=1, population=setting.population)
    assert res["cumulative_onsets"] == 0 and res["n_imported"] == 0


def test_reported_never_exceed_onsets(setting):
    dates = pd.date_range("2027-01-01", "2027-12-31", freq="D")
    fc = st.forcing(dates, setting, warm=True)
    imports = st.import_profile(dates, setting) * setting.imports_per_year
    for seed in range(5):
        res = st.simulate_season(fc, 4.8, 10.0, 0.6, imports, seed=seed, population=setting.population)
        assert res["cumulative_reported"] <= res["cumulative_onsets"]
        assert np.all(res["onsets"] >= 0)


def test_the_import_profile_is_a_distribution(setting):
    p = st.import_profile(pd.date_range("2027-01-01", "2027-12-31", freq="D"), setting)
    assert np.isclose(p.sum(), 1.0) and np.all(p > 0)


def test_a_setting_with_no_travel_data_spreads_arrivals_evenly():
    flat = st.Setting(population=1e6, climatology=(27.0,) * 12)
    p = st.import_profile(pd.date_range("2027-01-01", "2027-12-31", freq="D"), flat)
    assert np.allclose(p, p[0])


def test_a_warm_year_is_warmer_than_the_climatology(setting):
    dates = pd.date_range("2027-06-01", "2027-09-30", freq="D")
    clim = st.temperature(dates, setting)
    warm = st.temperature(dates, setting, warm=True)
    assert warm.mean() > clim.mean()
    assert np.allclose(st.temperature(dates, setting, dT=2.0), clim + 2.0)


def test_chunking_and_workers_do_not_change_results(setting):
    """Seeds are a function of the work unit and the draw index, never of a running counter.

    That is what lets someone run the same projection on one core or on sixteen and get the same
    answer, and it is the reason the ``workers`` flag can be described as buying time and nothing
    else.
    """
    key = ("2027-01-01", "2028-12-31", setting, True, 0.0)
    tasks = [(key, "as_observed", 0.996, 365, 700000, w, 0, DRAWS) for w in (2, 11)]
    serial = st._map(st._e1_chunk, tasks, 1)
    parallel = st._map(st._e1_chunk, tasks, 3)
    for a, b in zip(serial, parallel, strict=True):
        assert a[0] == b[0]
        assert np.array_equal(a[2], b[2])
        assert np.array_equal(a[3], b[3])


def test_the_scenario_grid_keeps_its_order():
    """Cell order fixes the seeds, so inserting a scenario in the middle would move every result."""
    cells = st._e2_cells()
    assert cells[0] == ("climatology", False, 0.0, 0.5, "as_observed")
    assert len(cells) == 14  # four climates x three importation levels, plus two extra policies
    assert len({(c[0], c[3], c[4]) for c in cells}) == len(cells)
    warm = [c for c in cells if c[1] and c[3] == 1.0]
    assert {c[4] for c in warm} == set(st.CONTROL_POLICIES)


def test_a_window_of_vulnerability_covers_the_whole_year(setting):
    rows = st.window_of_vulnerability(DRAWS[:2], s0=1.0, setting=setting, year=2027, horizon_days=120)
    assert [r["week"] for r in rows] == list(range(1, 53))
    assert all(0 <= r["p_ge25_pct"] <= 100 for r in rows)
