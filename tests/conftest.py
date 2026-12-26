"""Fixtures shared by the tests.

Every test runs against the synthetic city, whose data are generated from known parameters by
`examples/synthetic_city/make_data.py`. That keeps the test suite self-contained: it depends on
no surveillance series, no download and no licence, and the truth behind every number is in the
generator.

The data are not committed, because the generator is their real source and a copy of them in the
repository would eventually drift away from it. The fixture writes them on first use.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from arbofit.mechanistic import stochastic as st
from arbofit.study import Study

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_city"
STUDY = EXAMPLE / "synthetic_city.yaml"


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture(scope="session")
def study() -> Study:
    """The synthetic study, generating its data if they are not on disk yet."""
    if not (EXAMPLE / "data" / "local_cases.csv").exists():
        sys.path.insert(0, str(EXAMPLE))
        runpy.run_path(str(EXAMPLE / "make_data.py"), run_name="__main__")
    return Study.from_yaml(STUDY)


@pytest.fixture(scope="session")
def truth() -> dict:
    """The parameters the synthetic data were generated from."""
    sys.path.insert(0, str(EXAMPLE))
    from make_data import TRUTH  # noqa: PLC0415

    return TRUTH


@pytest.fixture(scope="session")
def setting(study) -> st.Setting:
    return study.setting()


@pytest.fixture(scope="session")
def season(study):
    """The fitted season's forcing, built once because the interpolation is not free."""
    return study.season()
