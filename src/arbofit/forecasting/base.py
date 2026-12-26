"""Shared plumbing for the forecasters.

Every forecaster has the same signature

    model(train, future, horizons, rng) -> {h: 23 predictive quantiles}

``train`` holds every row observable at the forecast origin, and ``future`` one row per horizon
carrying the origin's own feature vector plus the target week's calendar fields. Because the
design row belongs to the origin and never to the target week, each model is a direct h-step
forecaster and no covariate from the future can leak into it.

That is the property worth insisting on. A backtest that lets a model see the weather of the week
it is predicting reports a skill nobody can reproduce in an outbreak, where the weather of next
month is not known either.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import nb_quantiles

# The features a study file can always supply: the calendar, the history of the series itself, and
# temperature with the thermal suitability derived from it. A place with rainfall or humidity can
# do better, and nothing here stops a user adding columns to the panel.
FEATURES = [
    "sin1",
    "cos1",
    "sin2",
    "cos2",
    "sin3",
    "cos3",
    "cases_lag1",
    "cases_lag2",
    "cases_lag3",
    "cases_lag4",
    "cases_lag6",
    "cases_lag8",
    "cases_lag12",
    "cases_lag52",
    "cases_ma4",
    "cases_ma8",
    "cases_ma12",
    "log_growth4",
    "cum104_rate",
    "tavg_lag4",
    "tavg_lag8",
    "r0rel_lag4",
    "r0rel_lag8",
    "r0rel_lag12",
    "r0rel_win4_8",
    "mech_vc_index_lag4",
    "mech_vc_index_lag8",
    "mech_RTprod4_8",
]

MAX_TRAIN_WEEKS = 520  # ten years: caps the cost of the models whose fitting time grows with length
MIN_TRAIN_ROWS = 60


def feature_matrix(df: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    """Design matrix with the count-valued columns on the log1p scale."""
    X = df[features or FEATURES].copy()
    for c in X.columns:
        if c.startswith("cases_") or c.startswith("cum"):
            X[c] = np.log1p(X[c].astype(float))
    return X.to_numpy(dtype=float)


def direct_training_set(train: pd.DataFrame, h: int, features: list[str] | None = None):
    """Rows whose target is the count ``h`` weeks after the feature row."""
    cols = features or FEATURES
    d = train.copy()
    d["y"] = d.total_cases.shift(-h)
    d = d.dropna(subset=["y"] + cols)
    return feature_matrix(d, cols), d.y.to_numpy(dtype=float)


def origin_row(future: pd.DataFrame, h: int, features: list[str] | None = None) -> np.ndarray | None:
    """Feature vector at the origin for horizon ``h``, or None if anything is missing."""
    x = feature_matrix(future.loc[future.h == h], features)
    return x if np.all(np.isfinite(x)) else None


def nb_dispersion(y: np.ndarray, fitted: np.ndarray, floor: float = 0.3) -> float:
    """Method-of-moments negative-binomial size from in-sample residuals."""
    y = np.asarray(y, float)
    f = np.clip(np.asarray(fitted, float), 1e-6, None)
    v, m = np.mean((y - f) ** 2), np.mean(f)
    return max(m**2 / max(v - m, 1e-6), floor)


def persistence(
    train: pd.DataFrame, future: pd.DataFrame, horizons: list[int], rng: np.random.Generator
) -> dict[int, np.ndarray]:
    """The last observed count, with a negative-binomial spread from the last 12 weekly changes.

    Every benchmark needs a forecaster that cannot be beaten by accident. This one is also the
    fallback whenever another model cannot be fitted, so each model returns something at every
    origin and the scores stay matched across models.
    """
    y = train.total_cases.to_numpy(dtype=float)
    last = max(y[-1], 0.2)
    diffs = np.diff(y[-12:]) if len(y) > 13 else np.array([1.0])
    var = max(float(np.var(diffs)), last)
    k = max(last**2 / max(var - last, 1e-6), 0.4)
    return {h: nb_quantiles(last, k / np.sqrt(h)) for h in horizons}


def fallback(train, future, h, rng) -> np.ndarray:
    return persistence(train, future, [h], rng)[h]
