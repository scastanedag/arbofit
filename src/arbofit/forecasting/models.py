"""The forecasters the benchmark runs.

Six of them, chosen so that the whole benchmark installs in seconds and runs anywhere: a naive
baseline nobody should lose to, a seasonal baseline that knows only the calendar, two statistical
models, one mechanistic time-series model and one machine-learning model. Between them they cover
the ways a weekly case series is usually predicted, and they need nothing beyond numpy, scipy,
statsmodels and scikit-learn.

    persistence     the last observed count, with a spread from recent changes
    climatology     counts seen in the same week of year in earlier seasons
    sarima          a seasonal ARIMA on log counts
    glm_nb          a negative-binomial regression on lags, harmonics and temperature
    tsir            time-series SIR, with susceptibles reconstructed from cumulative cases
    renewal         a renewal projection with a seasonal reproduction-number profile
    rf_growth       a random forest on weekly log growth, simulated forward with its own errors

Each returns 23 predictive quantiles per horizon, the format the scoring rules expect, and each
falls back to persistence when the history is too short to fit it. That matters for the scores:
every model must answer at every origin, or the comparison is between different sets of weeks.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import lsq_linear

from .base import MAX_TRAIN_WEEKS, fallback, persistence
from .metrics import QUANTILES, empirical_quantiles, nb_quantiles

# Weather the panel always has. A study with rainfall or humidity can add columns and name them
# here; nothing else in the module needs to change.
WEATHER = ["tavg", "r0rel"]
GLM_CLIMATE = ["r0rel_lag4", "r0rel_lag8", "r0rel_lag12", "tavg_lag4", "tavg_lag8"]
GLM_AUTOREG = {
    "l1": "cases_lag1",
    "l2": "cases_lag2",
    "l4": "cases_lag4",
    "l8": "cases_lag8",
    "l52": "cases_lag52",
    "ma4": "cases_ma4",
    "ma8": "cases_ma8",
}


# ------------------------------------------------------------------------------------ baselines
def climatology(train, future, horizons, rng):
    """Counts in the target week of year, plus or minus two weeks, pooled over the seasons seen."""
    woy_train = train.week_start_date.dt.isocalendar().week.astype(int).to_numpy()
    y = train.total_cases.to_numpy(dtype=float)
    out = {}
    for h in horizons:
        woy = int(future.loc[future.h == h, "woy"].iloc[0])
        window = [(woy + d - 1) % 52 + 1 for d in range(-2, 3)]
        s = y[np.isin(woy_train, window)]
        out[h] = empirical_quantiles(s) if len(s) >= 10 else nb_quantiles(np.mean(y), 1.0)
    return out


# ---------------------------------------------------------------------------------- statistical
def sarima(train, future, horizons, rng):
    """Seasonal ARIMA(1,0,1)(1,1,1,52) on log1p counts."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = np.log1p(train.total_cases.to_numpy(dtype=float))[-MAX_TRAIN_WEEKS:]
    if len(y) < 110:  # two seasons plus a margin, or the seasonal difference has nothing to work on
        return persistence(train, future, horizons, rng)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(
                y,
                order=(1, 0, 1),
                seasonal_order=(1, 1, 1, 52),
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=50, method="lbfgs")
        fc = res.get_forecast(steps=max(horizons))
        mean, se = fc.predicted_mean, np.sqrt(np.clip(fc.var_pred_mean, 1e-8, None))
        z = stats.norm.ppf(QUANTILES)
        # A seasonal difference on a sparse series can send the upper quantiles far enough up the
        # log scale to overflow. The same cap the simulation models use applies here: no forecast
        # beyond a few times the largest count the place has ever reported.
        cap = np.log1p(5.0 * max(float(train.total_cases.max()), 1.0))
        return {h: np.expm1(np.clip(mean[h - 1] + se[h - 1] * z, 0.0, cap)) for h in horizons}
    except (ValueError, np.linalg.LinAlgError):
        return persistence(train, future, horizons, rng)


def _glm_design(df: pd.DataFrame) -> pd.DataFrame:
    X = {"const": np.ones(len(df))}
    for k in (1, 2, 3):
        X[f"sin{k}"], X[f"cos{k}"] = df[f"sin{k}"].to_numpy(), df[f"cos{k}"].to_numpy()
    for name, col in GLM_AUTOREG.items():
        X[name] = np.log1p(df[col].to_numpy(dtype=float))
    for c in GLM_CLIMATE:
        X[c] = df[c].to_numpy(dtype=float)
    return pd.DataFrame(X)


def fit_nb_glm(X: np.ndarray, y: np.ndarray, max_iter: int = 60) -> tuple[np.ndarray, float]:
    """Negative-binomial GLM with a log link, by IRLS alternating with a moment update of the size.

    Written out rather than taken from a library because it is twenty lines, it is called at every
    origin of every backtest, and the alternation with the dispersion update is what keeps the
    intervals honest on counts that are overdispersed.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(max(y.mean(), 0.5))
    k = 2.0
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -12, 12)
        mu = np.exp(eta)
        w = mu / (1 + mu / k)
        z = eta + (y - mu) / np.clip(mu, 1e-8, None)
        A = X.T @ (w[:, None] * X) + 1e-6 * np.eye(X.shape[1])
        new = np.linalg.solve(A, X.T @ (w * z))
        if not np.all(np.isfinite(new)):
            break
        converged = np.max(np.abs(new - beta)) < 1e-7
        beta = new
        if converged:
            break
        mu = np.exp(np.clip(X @ beta, -12, 12))
        k = float(np.clip(np.mean(mu) ** 2 / max(np.mean((y - mu) ** 2) - np.mean(mu), 1e-6), 0.2, 200))
    return beta, k


def glm_nb(train, future, horizons, rng):
    # A log link extrapolates without limit, and on a sparse series one origin with a large lag
    # can send the fitted mean into six figures. Every simulation model here caps its trajectory
    # at a few times the largest count on record; the regression needs the same guard, or one
    # absurd origin decides the benchmark.
    cap = 5.0 * max(float(train.total_cases.max()), 1.0)
    out = {}
    for h in horizons:
        d = train.copy()
        d["y"] = d.total_cases.shift(-h)
        d = d.dropna(subset=["y", "cases_lag52", "cases_ma8"] + GLM_CLIMATE)
        if len(d) < 80:
            out[h] = fallback(train, future, h, rng)
            continue
        X = _glm_design(d)
        beta, k = fit_nb_glm(X.to_numpy(), d.y.to_numpy())
        xf = _glm_design(future.loc[future.h == h])[X.columns].to_numpy()
        if not np.all(np.isfinite(xf)):
            out[h] = fallback(train, future, h, rng)
            continue
        mu = min(float(np.exp(np.clip(xf @ beta, -12, 12))[0]), cap)
        out[h] = nb_quantiles(mu, k)
    return out


# ----------------------------------------------------------------------------------- mechanistic
def tsir(train, future, horizons, rng):
    """Time-series SIR.

    Susceptibles are reconstructed by regressing cumulative recruitment on cumulative reported
    cases, which also estimates the reporting ratio. Recruitment is a constant per-capita birth
    rate over a 75-year life span, because a study file carries no birth series.

    This model is for an endemic setting. Its spread comes from the residual scatter of a
    regression on log counts, and where most weeks are zero that scatter is far too small: on the
    synthetic example its 95% intervals cover 14 per cent of the observations. Read its coverage
    columns before reading its score, which is the reason they are in the table.
    """
    d = train.dropna(subset=["total_cases"]).reset_index(drop=True)
    if len(d) < 160:
        return persistence(train, future, horizons, rng)
    infected = d.total_cases.to_numpy(dtype=float)
    pop = float(d["pop"].iloc[-1])
    births = pop / (75 * 52)
    cum_i, cum_b = np.cumsum(infected), np.cumsum(np.full(len(infected), births))
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(infected)), cum_i]), cum_b, rcond=None)
    rho_inv = coef[1]
    susceptible = np.clip(0.3 * pop + (cum_b - coef[0] - rho_inv * cum_i), 1.0, pop)

    woy = d.week_start_date.dt.isocalendar().week.astype(int).to_numpy()
    season = pd.get_dummies(pd.cut(woy[:-1], bins=np.arange(0, 54, 4), labels=False)).to_numpy(float)
    X = np.column_stack([season, np.log(np.clip(infected[:-1], 0.5, None)), np.log(susceptible[:-1])])
    y = np.log(np.clip(infected[1:], 0.5, None))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    sd = float(np.std(y - X @ beta, ddof=1))

    n_sim, hmax = 500, max(horizons)
    sims = np.zeros((n_sim, hmax))
    for s in range(n_sim):
        i_cur, s_cur = infected[-1], susceptible[-1]
        for step in range(hmax):
            w = int(future.loc[future.h == step + 1, "woy"].iloc[0]) if (step + 1) in horizons else woy[-1]
            dummies = np.zeros(season.shape[1])
            dummies[min((w - 1) // 4, season.shape[1] - 1)] = 1
            x = np.r_[dummies, np.log(max(i_cur, 0.5)), np.log(max(s_cur, 1.0))]
            i_cur = min(np.exp(np.clip(x @ beta + rng.normal(0, sd), -5, 12)), pop / 10)
            s_cur = max(s_cur + births - rho_inv * i_cur, 1.0)
            sims[s, step] = i_cur
    return {h: empirical_quantiles(sims[:, h - 1]) for h in horizons}


def renewal(train, future, horizons, rng):
    """Renewal projection.

    R_t is estimated on a four-week trailing window and blended, as the horizon grows, into the
    seasonal median profile of the training period. The generation interval is a gamma with mean
    20 days and standard deviation 7, which is the dengue human-to-human interval through one
    mosquito generation.
    """
    d = train.dropna(subset=["total_cases"]).reset_index(drop=True)
    infected = d.total_cases.to_numpy(dtype=float)
    if len(infected) < 120:
        return persistence(train, future, horizons, rng)
    gi_mean, gi_sd, max_lag = 20 / 7.0, 7 / 7.0, 8
    shape, scale = (gi_mean / gi_sd) ** 2, gi_sd**2 / gi_mean
    w = np.diff(stats.gamma.cdf(np.arange(max_lag + 1), shape, scale=scale))
    w /= w.sum()
    force = np.array(
        [np.dot(w[: min(max_lag, t)], infected[t - 1 :: -1][: min(max_lag, t)]) for t in range(len(infected))]
    )

    rt = np.full(len(infected), np.nan)
    for t in range(max_lag, len(infected)):
        den = force[max(0, t - 3) : t + 1].sum()
        rt[t] = infected[max(0, t - 3) : t + 1].sum() / den if den > 0 else np.nan
    woy = d.week_start_date.dt.isocalendar().week.astype(int).to_numpy()
    profile = pd.DataFrame({"woy": woy, "R": rt}).dropna().groupby("woy").R.median()
    profile = profile.reindex(range(1, 54)).interpolate().bfill().ffill()
    # In a place with no long-run trend the seasonal profile must have a geometric mean of one.
    # Without that constraint the projection inherits any drift in the reporting series and runs
    # away from the data within a few weeks.
    profile /= float(np.exp(np.mean(np.log(np.clip(profile.to_numpy(), 0.05, 20)))))
    cap = 3.0 * float(np.max(infected))
    r_last = np.nanmedian(rt[-4:]) if np.isfinite(rt[-4:]).any() else 1.0
    recent = rt[-26:]
    log_sd = float(np.nanstd(np.log(np.clip(recent, 0.05, 20)), ddof=1)) if np.isfinite(recent).sum() > 5 else 0.4

    n_sim, hmax = 600, max(horizons)
    sims = np.zeros((n_sim, hmax))
    for s in range(n_sim):
        hist = list(infected[-max_lag:])
        for step in range(1, hmax + 1):
            wk = int(future.loc[future.h == step, "woy"].iloc[0]) if step in horizons else woy[-1]
            alpha = np.exp(-step / 6.0)
            log_r = (
                alpha * np.log(max(r_last, 0.05))
                + (1 - alpha) * np.log(max(float(profile.get(wk, r_last)), 0.05))
                + rng.normal(0, log_sd / np.sqrt(2))
            )
            mu = min(max(np.exp(log_r) * sum(w[j] * hist[-1 - j] for j in range(max_lag)), 1e-3), cap)
            draw = rng.negative_binomial(5, 5 / (5 + mu)) if mu < 5e4 else mu
            hist.append(draw)
            sims[s, step - 1] = draw
    return {h: empirical_quantiles(sims[:, h - 1]) for h in horizons}


# ------------------------------------------------------------------------------ machine learning
@dataclass(frozen=True)
class ErrorModel:
    """Persistent process error (sigma, phi) plus counting noise (tau^2).

    A forecast simulated forward needs an error model of its own or its intervals collapse. This
    is the state-space error of Johansson et al.: the moments of the one-step residuals,
    E[e^2] = sigma^2 + 2 tau^2 / n and E[e_t e_{t-1}] = phi sigma^2 - tau^2 / n, are linear in
    (sigma^2, tau^2, phi sigma^2) and are fitted by bounded least squares. Counting noise falls
    as 1/n, which is why a large epidemic is more predictable than a small one.

    The residuals come from a single temporal hold-out, the last 30 per cent of the training
    weeks, rather than a full expanding-window backtest, to keep the cost per origin small.
    """

    sigma: float
    phi: float
    tau2: float

    @classmethod
    def fit(cls, residual: np.ndarray, cases: np.ndarray) -> ErrorModel:
        e = np.asarray(residual, float)
        n = np.maximum(np.asarray(cases, float), 1.0)
        rows = [np.column_stack([np.ones_like(n), 2.0 / n, np.zeros_like(n)])]
        rhs = [e**2]
        if len(e) > 2:
            rows.append(np.column_stack([np.zeros(len(e) - 1), -1.0 / n[1:], np.ones(len(e) - 1)]))
            rhs.append(e[1:] * e[:-1])
        sol = lsq_linear(np.vstack(rows), np.concatenate(rhs), bounds=([1e-6, 0.0, 0.0], [np.inf, np.inf, np.inf]))
        sigma2, tau2, c = sol.x
        return cls(sigma=float(np.sqrt(sigma2)), phi=float(min(c / sigma2, 0.99)), tau2=float(tau2))


POOL_HALF_WIDTH = 2  # weeks either side of the target week of year


def weekly_climatology(train: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Mean vector and covariance of the weekly weather for each week of the year."""
    woy = train.week_start_date.dt.isocalendar().week.astype(int).to_numpy()
    weather = train[WEATHER].to_numpy(dtype=float)
    table = {}
    for s in range(1, 54):
        dist = np.minimum(np.abs(woy - s), 53 - np.abs(woy - s))
        pool = weather[(dist <= POOL_HALF_WIDTH) & np.all(np.isfinite(weather), axis=1)]
        if len(pool) < 3:
            pool = weather[np.all(np.isfinite(weather), axis=1)]
        table[s] = (pool.mean(0), np.cov(pool.T) + 1e-6 * np.eye(len(WEATHER)))
    return table


def _design(x: np.ndarray, w_next: np.ndarray, w_now: np.ndarray, woy: np.ndarray) -> np.ndarray:
    ang = 2 * np.pi * np.asarray(woy, float) / 52.18
    return np.column_stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang), x, w_next, w_now])


def rf_growth(train, future, horizons, rng, n_samples: int = 500):
    """A random forest on weekly log growth, simulated forward with sampled weather.

    The forest predicts the change in log counts from one week to the next, given the current
    count, this week's and next week's weather and the time of year. Running it forward needs
    weather it does not have, so each step draws it from the week's climatology, and the error
    model supplies the rest of the spread.
    """
    from sklearn.ensemble import RandomForestRegressor

    d = train.dropna(subset=["total_cases"] + WEATHER).reset_index(drop=True)
    if len(d) < 160:
        return persistence(train, future, horizons, rng)
    x = np.log1p(d.total_cases.to_numpy(dtype=float))
    weather = d[WEATHER].to_numpy(dtype=float)
    woy = d.week_start_date.dt.isocalendar().week.astype(int).to_numpy()
    X = _design(x[:-1], weather[1:], weather[:-1], woy[:-1])
    delta = np.diff(x)

    def forest():
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=1)

    split = int(0.7 * len(delta))
    resid = delta[split:] - forest().fit(X[:split], delta[:split]).predict(X[split:])
    err = ErrorModel.fit(resid, d.total_cases.to_numpy(float)[split:-1])
    model = forest().fit(X, delta)
    clim = weekly_climatology(d)

    hmax, cap = max(horizons), np.log1p(5.0 * d.total_cases.max())
    n0 = max(float(d.total_cases.iloc[-1]), 1.0)
    xs = x[-1] + rng.normal(0, 0.1, n_samples) - rng.normal(0, np.sqrt(err.tau2 / n0), n_samples)
    eta = rng.normal(0, err.sigma, n_samples)
    w_now = np.repeat(weather[-1][None], n_samples, axis=0)
    week = int(woy[-1])
    out_samples = np.zeros((n_samples, hmax))
    for step in range(hmax):
        week = week % 53 + 1
        mean, cov = clim[week]
        w_next = rng.multivariate_normal(mean, cov, size=n_samples)
        f = model.predict(_design(xs, w_next, w_now, np.full(n_samples, week - 1)))
        eta = err.phi * eta + rng.normal(0, err.sigma * np.sqrt(1 - err.phi**2), n_samples)
        xs = np.clip(xs + f + eta, 0.0, cap)
        n_t = np.maximum(np.expm1(xs), 1.0)
        out_samples[:, step] = np.clip(np.expm1(xs + rng.normal(0, np.sqrt(err.tau2 / n_t))), 0, None)
        w_now = w_next
    return {h: empirical_quantiles(out_samples[:, h - 1]) for h in horizons}


MODELS = {
    "persistence": persistence,
    "climatology": climatology,
    "sarima": sarima,
    "glm_nb": glm_nb,
    "tsir": tsir,
    "renewal": renewal,
    "rf_growth": rf_growth,
}

DISPLAY_NAME = {
    "persistence": "Persistence",
    "climatology": "Seasonal climatology",
    "sarima": "SARIMA",
    "glm_nb": "Negative-binomial GLM",
    "tsir": "Time-series SIR",
    "renewal": "Renewal",
    "rf_growth": "Random forest on growth",
}
