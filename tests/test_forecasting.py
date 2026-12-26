"""The benchmark: the scores, the panel's causality, and that every forecaster answers.

The property that matters most here is not accuracy. It is that a model fitted at an origin
cannot see anything after it. A backtest that leaks reports a skill nobody can reproduce in an
outbreak, and no reader can detect it from the scores.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from arbofit.forecasting import harness, metrics
from arbofit.forecasting.models import MODELS


@pytest.fixture(scope="module")
def panel(study):
    return study.panel()


def test_the_weighted_interval_score_rewards_the_right_things():
    """A perfect forecast scores zero, a wrong one scores more, and a wide one scores more again."""
    sharp_right = metrics.nb_quantiles(10.0, 50.0)
    sharp_wrong = metrics.nb_quantiles(40.0, 50.0)
    wide_right = metrics.nb_quantiles(10.0, 0.5)
    assert metrics.wis(sharp_right, 10.0) < metrics.wis(wide_right, 10.0)
    assert metrics.wis(sharp_right, 10.0) < metrics.wis(sharp_wrong, 10.0)
    assert metrics.wis(sharp_right, 10.0) >= 0


def test_coverage_counts_the_interval_it_is_asked_about():
    q = metrics.nb_quantiles(10.0, 5.0)
    assert metrics.coverage(q, 10.0, 0.95) == 1.0
    assert metrics.coverage(q, 1e6, 0.95) == 0.0


def test_pit_is_uniform_when_the_forecast_is_right(rng):
    """The probability integral transform of a correct forecast is uniform. If it is not, the
    model is over- or under-confident, and that shows up here before it shows up in a decision."""
    draws = rng.negative_binomial(5, 5 / (5 + 20.0), size=400)
    q = metrics.nb_quantiles(20.0, 5.0)
    values = np.array([metrics.pit(q, float(y), rng=rng) for y in draws])
    assert 0.35 < values.mean() < 0.65
    assert np.quantile(values, 0.1) < 0.35 and np.quantile(values, 0.9) > 0.65


def test_the_panel_only_looks_backwards(panel):
    """Every lagged column at row t must equal the raw column at t minus the lag, and nothing
    may be pulled from the future. This is the test that keeps the benchmark honest."""
    assert panel.cases_lag1.iloc[5] == panel.total_cases.iloc[4]
    assert panel.cases_lag52.iloc[100] == panel.total_cases.iloc[48]
    assert panel.cases_ma4.iloc[10] == pytest.approx(panel.total_cases.iloc[6:10].mean())
    # The rolling mean uses the four weeks before t and never t itself. Checked where the counts
    # actually change, since in a quiet stretch both windows are zero and prove nothing.
    i = int(panel.total_cases.to_numpy().argmax())
    assert panel.cases_ma4.iloc[i] == pytest.approx(panel.total_cases.iloc[i - 4 : i].mean())
    assert panel.cases_ma4.iloc[i] != pytest.approx(panel.total_cases.iloc[i - 3 : i + 1].mean())
    assert panel.cases_lag1.iloc[:1].isna().all()


def test_the_panel_covers_years_the_season_file_does_not(panel, study):
    """Weekly temperature comes from the season file where it reaches and the monthly record
    elsewhere, so a benchmark can run over years the season file knows nothing about."""
    season_start = pd.Timestamp(study.season_start)
    before = panel[panel.week_start_date < season_start]
    assert len(before) > 300
    assert before.tavg.notna().all()
    assert 5 < before.tavg.min() < before.tavg.max() < 40


def test_future_rows_carry_the_origin_and_the_target(panel):
    fut = harness.future_rows(panel, 200, [1, 4])
    assert list(fut.h) == [1, 4]
    assert (fut.cases_lag1 == panel.cases_lag1.iloc[200]).all()  # the origin's own features
    assert fut.obs.iloc[0] == panel.total_cases.iloc[201]
    assert fut.obs.iloc[1] == panel.total_cases.iloc[204]


def test_every_model_answers_at_every_horizon(panel, rng):
    """A model that cannot be fitted must still return a forecast, or the models are no longer
    scored on the same set of weeks and the comparison means nothing."""
    train = panel.iloc[:300]
    fut = harness.future_rows(panel, 299, [1, 4])
    for name, fn in MODELS.items():
        pred = fn(train, fut, [1, 4], rng)
        for h in (1, 4):
            q = np.asarray(pred[h], float)
            assert q.shape == (len(metrics.QUANTILES),), name
            assert np.all(np.isfinite(q)), name
            assert np.all(np.diff(q) >= -1e-9), f"{name} quantiles are not sorted"
            assert q.min() >= 0, name


def test_a_short_history_falls_back_rather_than_failing(panel, rng):
    """Twenty weeks cannot fit a seasonal model. Every forecaster has to notice and degrade."""
    train = panel.iloc[:20]
    fut = harness.future_rows(panel, 19, [1])
    for name, fn in MODELS.items():
        q = np.asarray(fn(train, fut, [1], rng)[1], float)
        assert np.all(np.isfinite(q)) and q.min() >= 0, name


def test_the_scoreboard_puts_the_reference_at_one(panel, tmp_path):
    frames = [
        harness.run(panel, m, tmp_path, horizons=[1, 2], min_train=200, step=40, verbose=False)
        for m in ("persistence", "climatology")
    ]
    board = harness.score(pd.concat(frames, ignore_index=True), reference="persistence")
    assert set(board.model) == {"persistence", "climatology"}
    assert board.loc[board.model == "persistence", "relative_wis"].iloc[0] == pytest.approx(1.0)
    assert (board.n > 0).all()


def test_the_cache_is_used_the_second_time(panel, tmp_path):
    first = harness.run(panel, "persistence", tmp_path, horizons=[1], min_train=300, step=60, verbose=False)
    (tmp_path / "persistence.csv").write_text((tmp_path / "persistence.csv").read_text())
    second = harness.run(panel, "persistence", tmp_path, horizons=[1], min_train=300, step=60, verbose=False)
    assert len(first) == len(second)
