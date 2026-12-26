"""Proper scoring rules and calibration diagnostics for quantile forecasts.

Forecasts are represented by 23 predictive quantiles, the format of the US CDC forecast hubs. The
primary score is the weighted interval score (WIS) of Bracher et al. (2021, PLoS Comput Biol
17:e1008618), which for this quantile set approximates the continuous ranked probability score.
Point accuracy (absolute error of the median, normalised RMSE), interval coverage, the probability
integral transform (PIT) and skill relative to a reference forecast complete the picture.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

QUANTILES = np.array(
    [
        0.01,
        0.025,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.95,
        0.975,
        0.99,
    ]
)
MEDIAN = int(np.flatnonzero(QUANTILES == 0.5)[0])
QCOLS = [f"q{int(round(1000 * p)):04d}" for p in QUANTILES]


def wis(q: np.ndarray, y: float, levels: np.ndarray = QUANTILES) -> float:
    """Weighted interval score of one quantile forecast.

    WIS = [ |y - m| / 2 + sum_k (alpha_k / 2) IS_alpha_k(y) ] / (K + 1/2), with the interval score
    IS_alpha = (u - l) + (2/alpha)(l - y)+ + (2/alpha)(y - u)+ for each central (1 - alpha) interval.
    """
    q = np.sort(np.asarray(q, dtype=float))
    k = MEDIAN
    total = abs(y - q[k]) / 2.0
    for i in range(k):
        alpha = 2.0 * levels[i]
        lo, hi = q[i], q[len(levels) - 1 - i]
        total += (alpha / 2.0) * ((hi - lo) + (2.0 / alpha) * max(lo - y, 0.0) + (2.0 / alpha) * max(y - hi, 0.0))
    return total / (k + 0.5)


def wis_decomposition(q: np.ndarray, y: float, levels: np.ndarray = QUANTILES) -> tuple[float, float, float]:
    """Split WIS into dispersion, overprediction and underprediction (they sum to WIS)."""
    q = np.sort(np.asarray(q, dtype=float))
    k = MEDIAN
    disp, over, under = 0.0, max(q[k] - y, 0.0) / 2.0, max(y - q[k], 0.0) / 2.0
    for i in range(k):
        alpha = 2.0 * levels[i]
        lo, hi = q[i], q[len(levels) - 1 - i]
        disp += (alpha / 2.0) * (hi - lo)
        over += max(lo - y, 0.0)
        under += max(y - hi, 0.0)
    norm = k + 0.5
    return disp / norm, over / norm, under / norm


def coverage(q: np.ndarray, y: float, level: float, levels: np.ndarray = QUANTILES) -> float:
    """1 if ``y`` lies in the central ``level`` interval, else 0 (quantiles interpolated linearly)."""
    q = np.sort(np.asarray(q, dtype=float))
    lo = np.interp((1 - level) / 2, levels, q)
    hi = np.interp(1 - (1 - level) / 2, levels, q)
    return float(lo <= y <= hi)


def pit(q: np.ndarray, y: float, levels: np.ndarray = QUANTILES, rng: np.random.Generator | None = None) -> float:
    """Randomised probability integral transform of ``y`` under a piecewise-linear predictive CDF.

    Ties (several quantiles equal to the observed count, frequent for low counts) are broken
    uniformly at random, as recommended for discrete outcomes (Czado et al. 2009).
    """
    q = np.sort(np.asarray(q, dtype=float))
    rng = rng or np.random.default_rng(0)
    if y < q[0]:
        return float(levels[0] * rng.uniform())
    if y > q[-1]:
        return float(levels[-1] + (1 - levels[-1]) * rng.uniform())
    if np.isclose(q, y).any():
        below = q < y - 1e-9
        lo = float(levels[below].max()) if below.any() else 0.0
        hi = float(levels[q <= y + 1e-9].max())
        return float(rng.uniform(lo, hi))
    return float(np.interp(y, q, levels))


def exceedance_probability(q: np.ndarray, threshold: float, levels: np.ndarray = QUANTILES) -> float:
    """P(Y > threshold) from the piecewise-linear predictive CDF, with flat tails beyond 1% and 99%."""
    q = np.sort(np.asarray(q, dtype=float))
    if threshold <= q[0]:
        return float(1 - levels[0] * (threshold / q[0] if q[0] > 0 else 1.0))
    if threshold >= q[-1]:
        return float((1 - levels[-1]) * np.exp(-(threshold - q[-1]) / max(q[-1] - q[-3], 1.0)))
    # np.interp needs strictly increasing x; collapse duplicated quantiles first
    xs, idx = np.unique(q, return_index=True)
    return float(1 - np.interp(threshold, xs, levels[idx]))


def normalised_rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    """RMSE divided by the range of the observations (the nRMSE of Sebastianelli et al. 2024)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    span = np.ptp(y)
    return float(np.sqrt(np.mean((y - yhat) ** 2)) / span) if span > 0 else np.nan


def persistence_skill(y_next: np.ndarray, y_now: np.ndarray, yhat_next: np.ndarray) -> float:
    """Skill relative to persistence, S = 1 - SSE(model) / SSE(persistence), on the log1p scale.

    This is the score used by the growth-rate forecaster of Moretto (2025, github.com/giomoretto/
    dengue_epidemic_prediction); S > 0 means the model removes part of the persistence error.
    """
    a, b, f = np.log1p(y_next), np.log1p(y_now), np.log1p(np.clip(yhat_next, 0, None))
    return float(1 - np.sum((a - f) ** 2) / np.sum((a - b) ** 2))


def relative_wis(scores: pd.DataFrame, reference: str, by: list[str] | None = None) -> pd.DataFrame:
    """Geometric mean, over matched forecasts, of WIS(model) / WIS(reference).

    WIS is scale dependent and dengue counts span three orders of magnitude, so arithmetic means are
    dominated by the largest epidemics; the geometric mean of ratios weights every forecast equally.
    A small constant (0.5 cases) keeps zero-WIS forecasts finite.
    """
    by = by or []
    key = ["city", "origin", "h"]
    ref = scores.loc[scores.model == reference, key + ["wis"]].rename(columns={"wis": "wis_ref"})
    m = scores.merge(ref, on=key)
    m["log_ratio"] = np.log((m.wis + 0.5) / (m.wis_ref + 0.5))
    g = m.groupby(["model"] + by)
    out = g.log_ratio.agg(["mean", "count"]).rename(columns={"count": "n"})
    out["rel_wis"] = np.exp(out["mean"])
    return out.drop(columns="mean").reset_index()


def permutation_test(log_ratios: np.ndarray, n_perm: int = 10000, seed: int = 1) -> float:
    """Two-sided sign-flip permutation p-value for a mean log WIS ratio of zero."""
    x = np.asarray(log_ratios, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    obs = abs(x.mean())
    flips = rng.choice([-1.0, 1.0], size=(n_perm, len(x)))
    null = np.abs((flips * x).mean(axis=1))
    return float((1 + np.sum(null >= obs)) / (n_perm + 1))


def nb_quantiles(mu: float, k: float) -> np.ndarray:
    """Quantiles of a negative binomial with mean ``mu`` and size ``k``."""
    mu, k = max(float(mu), 1e-6), max(float(k), 0.05)
    return stats.nbinom.ppf(QUANTILES, k, k / (k + mu))


def empirical_quantiles(samples: np.ndarray) -> np.ndarray:
    return np.percentile(np.asarray(samples, float), 100 * QUANTILES)


def lognormal_quantiles(mu_log1p: float, sd: float) -> np.ndarray:
    """Quantiles on the count scale of a normal predictive distribution for log1p(y)."""
    return np.clip(np.expm1(mu_log1p + sd * stats.norm.ppf(QUANTILES)), 0.0, None)
