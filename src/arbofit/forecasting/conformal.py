"""Conformal recalibration of predictive intervals.

Chen & Moraga (2026, npj Digital Public Health 1:11) attach prediction intervals to LSTM point
forecasts with a residual-based conformal procedure on rolling-origin errors. We apply the same idea
to every model in the benchmark: at each origin, the log-scale errors of the model's medians for
targets already observed (same city and horizon) form the calibration set, and the forecast's
quantiles are replaced by

    expm1( log1p(median) + Q_hat(level) ),

where Q_hat is the empirical quantile of the calibration errors with the finite-sample correction
ceil((n + 1) level) / n (Vovk, Gammerman & Shafer 2005). This guarantees marginal coverage under
exchangeability of the errors, which seasonal epidemics only approximate, so coverage is checked
empirically rather than assumed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import MEDIAN, QCOLS, QUANTILES, coverage, wis

MIN_CALIBRATION = 8


def conformal_quantiles(errors: np.ndarray, levels: np.ndarray = QUANTILES) -> np.ndarray:
    e = np.sort(np.asarray(errors, float))
    n = len(e)
    out = []
    for p in levels:
        # upper tail uses ceil((n+1)p)/n, lower tail the mirror image
        k = np.ceil((n + 1) * p) if p >= 0.5 else np.floor((n + 1) * p)
        out.append(e[int(np.clip(k - 1, 0, n - 1))])
    return np.array(out)


def recalibrate(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Conformalised copy of every model's forecasts (model name suffixed with ``+cp``)."""
    rows = []
    f = forecasts.copy()
    f["origin_ts"], f["target_ts"] = pd.to_datetime(f.origin), pd.to_datetime(f.target)
    f["err"] = np.log1p(f.obs) - np.log1p(f["median"])
    for (city, model, h), g in f.groupby(["city", "model", "h"]):
        g = g.sort_values("origin_ts")
        for r in g.itertuples(index=False):
            past = g.loc[g.target_ts <= r.origin_ts, "err"].to_numpy()
            q = np.sort(np.asarray([getattr(r, c) for c in QCOLS], float))
            if len(past) >= MIN_CALIBRATION:
                q = np.clip(np.expm1(np.log1p(r.median) + conformal_quantiles(past)), 0, None)
            rows.append(
                dict(
                    city=city,
                    model=f"{model}+cp",
                    origin=r.origin,
                    target=r.target,
                    h=h,
                    obs=r.obs,
                    median=float(q[MEDIAN]),
                    wis=wis(q, r.obs),
                    ae=abs(r.obs - q[MEDIAN]),
                    cov50=coverage(q, r.obs, 0.5),
                    cov95=coverage(q, r.obs, 0.95),
                    calibrated=len(past) >= MIN_CALIBRATION,
                    n_calibration=len(past),
                    **dict(zip(QCOLS, q, strict=True)),
                )
            )
    return pd.DataFrame(rows)


def min_calibration_for(alpha: float) -> int:
    """Smallest calibration set for which the conformal quantile of a central 1 - alpha band is interior.

    The finite-sample correction takes the ceil((n + 1) p)-th sorted error, so for p = 1 - alpha / 2 it
    asks for a rank above n whenever n is small and falls back on the largest error seen. The largest of
    a handful of errors sits well below the quantile it stands in for, so the band is too narrow and
    under-covers however the level is set. Coverage therefore has to be read against this number rather
    than pooled over every forecast.
    """
    return int(np.ceil(2 / alpha - 1))


ACI_GAMMA = 0.03


def recalibrate_adaptive(forecasts: pd.DataFrame, gamma: float = ACI_GAMMA) -> pd.DataFrame:
    """Adaptive conformal intervals (Gibbs and Candes, 2021), suffix ``+aci``.

    Split conformal assumes the calibration errors are exchangeable with the one being predicted. In a
    seasonal epidemic they are not: errors are small through months of low incidence and large during
    growth, so a quantile learned mostly in quiet weeks is too narrow exactly when it matters. Adaptive
    conformal gives up the exchangeability assumption and targets coverage over time instead. Each
    interval carries its own miscoverage rate, which rises after the interval misses and falls after it
    covers,

        alpha <- alpha + gamma (alpha_target - miss),

    so realised coverage converges on the nominal level however the error distribution moves, at the
    cost of intervals whose width changes from one origin to the next.

    A rate is tracked per symmetric pair of quantiles, per city, model and horizon, and the pairs move
    independently because a forecaster can be badly calibrated at 95% and fine at 50%.

    The update uses only outcomes already known at the origin it is forecasting from. A forecast made
    at origin t for t + h is scored h weeks later, so feeding its hit or miss back at origin t would
    hand the method the answer it is being asked for. Each interval is held until its target date has
    passed and only then used to move the rate.
    """
    n_q = len(QUANTILES)
    pairs = [(i, n_q - 1 - i) for i in range(MEDIAN)]  # (lower, upper) index of each central interval
    rows = []
    f = forecasts.copy()
    f["origin_ts"], f["target_ts"] = pd.to_datetime(f.origin), pd.to_datetime(f.target)
    f["err"] = np.log1p(f.obs) - np.log1p(f["median"])
    for (city, model, h), g in f.groupby(["city", "model", "h"]):
        g = g.sort_values("origin_ts")
        alpha = {lo: 2 * float(QUANTILES[lo]) for lo, _ in pairs}
        target = dict(alpha)
        pending: list[tuple[pd.Timestamp, np.ndarray, float]] = []  # (target date, interval, outcome)
        for r in g.itertuples(index=False):
            # Everything whose target has come and gone by this origin can now move the rates.
            still = []
            for t_ts, q_issued, obs in pending:
                if t_ts <= r.origin_ts:
                    for lo, hi in pairs:
                        miss = 0.0 if q_issued[lo] <= obs <= q_issued[hi] else 1.0
                        alpha[lo] = float(np.clip(alpha[lo] + gamma * (target[lo] - miss), 1e-3, 0.999))
                else:
                    still.append((t_ts, q_issued, obs))
            pending = still

            past = g.loc[g.target_ts <= r.origin_ts, "err"].to_numpy()
            q = np.sort(np.asarray([getattr(r, c) for c in QCOLS], float))
            if len(past) >= MIN_CALIBRATION:
                levels = np.array(QUANTILES, float)
                for lo, hi in pairs:
                    a = min(max(alpha[lo], 1e-3), 0.999)
                    levels[lo], levels[hi] = a / 2, 1 - a / 2
                q = np.sort(np.clip(np.expm1(np.log1p(r.median) + conformal_quantiles(past, levels)), 0, None))
            pending.append((r.target_ts, q, float(r.obs)))
            rows.append(
                dict(
                    city=city,
                    model=f"{model}+aci",
                    origin=r.origin,
                    target=r.target,
                    h=h,
                    obs=r.obs,
                    median=float(q[MEDIAN]),
                    wis=wis(q, r.obs),
                    ae=abs(r.obs - q[MEDIAN]),
                    cov50=coverage(q, r.obs, 0.5),
                    cov95=coverage(q, r.obs, 0.95),
                    calibrated=len(past) >= MIN_CALIBRATION,
                    n_calibration=len(past),
                    **dict(zip(QCOLS, q, strict=True)),
                )
            )
    return pd.DataFrame(rows)
