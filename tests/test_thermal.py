import numpy as np

from arbofit.mechanistic import thermal


def test_optimum_and_limits_match_mordecai_2017():
    t_min, t_max, t_opt = thermal.thermal_limits()
    assert abs(t_opt - 29.0) < 0.15
    assert abs(t_min - 17.1) < 0.3
    assert abs(t_max - 34.6) < 0.3


def test_relative_r0_peaks_at_one_and_vanishes_outside_limits():
    T = np.arange(10, 40, 0.01)
    r = thermal.r0_relative(T)
    assert np.isclose(r.max(), 1.0)
    assert np.all(r[T < 17.0] == 0) and np.all(r[T > 34.7] == 0)


def test_traits_are_zero_outside_their_own_limits():
    for name, (_, _, t0, tm) in thermal.TRAITS.items():
        assert thermal.trait(name, t0 - 0.5) == 0
        assert thermal.trait(name, tm + 0.5) == 0
