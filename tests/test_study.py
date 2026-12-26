"""The study file: what it accepts, what it refuses, and what it builds.

A study file is the whole interface of this tool, so most of what can go wrong for a user goes
wrong here: a column named something else, a cumulative series that someone already differenced,
a temperature record that stops in the middle of the season. Every one of those should produce a
sentence that names the file and the fix, not a traceback from inside the sampler four hours later.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from arbofit.mechanistic import calibration as cal
from arbofit.study import Study, StudyError


def test_the_example_validates(study):
    assert study.validate() == []


def test_the_example_builds_a_season_of_the_right_shape(study):
    season = study.season()
    assert season.n_days == 245  # 1 May to 31 December
    assert season.population == 620_000
    assert len(season.imports) == 245
    assert np.isclose(season.imports.sum(), 31)  # the travellers the generator sent


def test_reports_land_on_the_right_days(study):
    labels, times, values = study.report_series()
    assert len(labels) == len(times) == len(values) == 26  # weekly from early July
    assert values.sum() > 0
    assert np.all(np.diff(times) == 7)


def test_the_example_carries_its_history_and_its_climate(study):
    history = study.history.read()
    assert len(history) == 13
    quiet = history.drop(index=2029)["local"]
    assert history.loc[2029, "local"] > 20 * quiet.mean()  # the outbreak dwarfs any quiet year
    assert (history["imported"] > 0).all()  # every quiet year still imported infections
    climatology = study.climatology()
    assert len(climatology) == 12
    assert max(climatology) > min(climatology) + 8  # a real seasonal swing


def test_the_climatology_window_changes_the_normal_season(study):
    """The record warms, so a normal season depends on which years are called normal."""
    from dataclasses import replace  # noqa: PLC0415

    whole_record = replace(study, climatology_years=None).climatology()
    reference = study.climatology()
    assert sum(whole_record) > sum(reference)


def test_priors_default_to_weakly_informative_values():
    p = cal.Priors()
    assert p.log_rt_max[1] >= 1.0
    assert p.rt_max_bounds[0] < p.rt_max_bounds[1]


def test_the_control_window_defaults_to_the_middle_of_the_season(study, tmp_path):
    """With no window given, the control midpoint is confined to the middle 60% of the season.

    A fit that is allowed to put control in the first or last days of the season has nothing to
    estimate it from there, and the walkers wander into the tails.
    """
    assert cal.Priors().tc_bounds is None
    bare = cal.Calibration(
        delay=study.delay_prior(), season=study.season(), reports=study.report_series(), priors=cal.Priors()
    )
    assert bare.priors.tc_bounds == (0.2 * 245, 0.8 * 245)
    assert study.calibration().priors.tc_bounds == (61, 184)  # the example sets its own


def write_study(tmp_path, overrides=None, data=None) -> str:
    """A minimal valid study on disk, with whatever the test wants changed."""
    (tmp_path / "data").mkdir(exist_ok=True)
    reports = data or "week_end,new_cases\n2027-07-10,2\n2027-07-17,5\n2027-07-24,9\n"
    (tmp_path / "data" / "cases.csv").write_text(reports)
    means = [26, 28, 29, 29, 28, 26, 22, 19]
    temps = "date,tmean\n" + "".join(f"2027-{m:02d}-15,{v}\n" for m, v in zip(range(5, 13), means, strict=True))
    (tmp_path / "data" / "temp.csv").write_text(temps)
    spec = {
        "name": "test_study",
        "location": "Nowhere",
        "population": 500000,
        "season": {"start": "2027-05-01", "end": "2027-12-31"},
        "data": {
            "reports": {"path": "data/cases.csv", "date": "week_end", "value": "new_cases"},
            "temperature": {"path": "data/temp.csv", "date": "date", "value": "tmean"},
        },
        "delay": {"mean": 18.0, "sd": 10.0},
    }
    for key, value in (overrides or {}).items():
        spec[key] = value
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(spec))
    return str(path)


def test_a_missing_column_is_reported_by_name(tmp_path):
    path = write_study(tmp_path, data="week_end,cases\n2027-07-10,2\n2027-07-17,5\n")
    study = Study.from_yaml(path)
    with pytest.raises(StudyError, match="new_cases"):
        study.report_series()


def test_a_cumulative_series_is_differenced(tmp_path):
    path = write_study(tmp_path, data="week_end,new_cases\n2027-07-10,2\n2027-07-17,7\n2027-07-24,16\n")
    spec = yaml.safe_load(Path(path).read_text())
    spec["data"]["reports"]["cumulative"] = True
    Path(path).write_text(yaml.safe_dump(spec))
    values = Study.from_yaml(path).report_series()[2]
    assert list(values) == [2, 5, 9]


def test_a_cumulative_series_that_goes_down_is_refused(tmp_path):
    path = write_study(tmp_path, data="week_end,new_cases\n2027-07-10,9\n2027-07-17,4\n")
    spec = yaml.safe_load(Path(path).read_text())
    spec["data"]["reports"]["cumulative"] = True
    Path(path).write_text(yaml.safe_dump(spec))
    with pytest.raises(StudyError, match="goes down"):
        Study.from_yaml(path).report_series()


def test_a_season_that_ends_before_it_starts_is_caught(tmp_path):
    path = write_study(tmp_path, overrides={"season": {"start": "2027-12-01", "end": "2027-06-01"}})
    assert any("ends before it starts" in p for p in Study.from_yaml(path).validate())


def test_weekly_imports_are_spread_over_the_days_they_cover(tmp_path):
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data" / "travel.csv").write_text("week_end,cases\n2027-07-10,7\n2027-07-17,14\n")
    path = write_study(tmp_path)
    spec = yaml.safe_load(Path(path).read_text())
    spec["data"]["imports"] = {"path": "data/travel.csv", "date": "week_end", "value": "cases"}
    Path(path).write_text(yaml.safe_dump(spec))
    imports = Study.from_yaml(path).imports_grid()
    assert np.isclose(imports.sum(), 21)
    # the second week's 14 cases are spread over its seven days, two a day
    day = (np.datetime64("2027-07-17") - np.datetime64("2027-05-01")).astype(int)
    assert np.isclose(imports[day], 2.0)


def test_a_study_without_a_long_record_cannot_be_projected(tmp_path):
    """Projections need twelve months of climatology, and saying so beats a wrong answer."""
    study = Study.from_yaml(write_study(tmp_path))
    with pytest.raises(StudyError, match="twelve"):
        study.climatology()


def test_a_study_without_history_cannot_be_fitted_across_seasons(tmp_path):
    study = Study.from_yaml(write_study(tmp_path))
    with pytest.raises(StudyError, match="history"):
        study.multiseason()
