"""Stochastic tau-leap version of the transmission model and the forward-looking experiments.

The deterministic model answers "how many"; this one answers "whether": the probability that an
introduction takes off, and the distribution of outbreak size and timing in future seasons. Rates are
identical to ``transmission``; on integer counts, transitions that deplete a compartment are binomial
with p = 1 - exp(-rate dt) and mosquito recruitment is Poisson, so each step's expected flux is the
ODE's. That is a statement about one step, not about the mean trajectory: incidence is a product of
two random states, so the mean final size of a large outbreak sits about 12% below the deterministic
one (173 400 +/- 5000 against 197 900 over 1500 runs of a warm 2027 with the 2026 import pressure).
Across runs the final size has a standard deviation of about 57% of its mean, and that spread, not a
discretisation error, is what moves the mean.

The published step is 0.125 d. What these experiments report is a probability of establishment, and
that is stable in the step: one import in week 13 of a warm 2027 establishes local transmission in
17.2%, 17.4% and 16.4% of 4000 runs at dt = 0.25, 0.125 and 0.0625 (all within Monte Carlo error of
each other), with at least 25 cases in 10.0%, 10.4% and 9.7%. The early dynamics also compound like a
branching process: against the 16.4% of a single import, two and three imports dropped on the same
day establish in 31.7% and 42.4% of runs, against the 30.2% and 41.6% that independence predicts.

Control here is case-triggered: u(t) ramps linearly to theta over ``ramp_days`` once cumulative
symptomatic onsets pass a trigger, after a detection lag. Imported infections arrive as a Poisson
process. Parameter uncertainty enters by drawing (R_T,max, phi, theta) jointly from the posterior.

Experiments
-----------
E1  Window of vulnerability: one imported case in week w; probability of local spread and its size.
E2  Season 2027 under combinations of climate, importation pressure and response policy.
E3  2027-2030 run continuously, so immunity accumulates across seasons.
"""

from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numba import njit

from . import transmission as tm

DT = 0.125
# Three ways a public-health system can behave, written as the three numbers that distinguish
# them: how many reported cases trigger a response, how long it then takes to reach the field, and
# how long it takes to reach full intensity. ``as_observed`` is calibrated from the study's own
# reports, so its intensity comes from the posterior rather than from this table.
CONTROL_POLICIES = {
    "no_control": dict(trigger=0.0, lag=0.0, ramp=21.0, use_theta=False),
    "as_observed": dict(trigger=30.0, lag=14.0, ramp=21.0, use_theta=True),
    "early_response": dict(trigger=10.0, lag=7.0, ramp=14.0, use_theta=True),
}


@dataclass(frozen=True)
class Setting:
    """What a projection needs to know about a place, in a form that survives being pickled.

    Projections run in worker processes started with ``forkserver``, which re-import this module
    rather than inheriting the parent's memory. Anything a worker needs has to travel inside the
    task, so every field here is a tuple or a float and the whole object is hashable and can key
    the forcing cache. `Study.setting` builds one from a study file and its data.

    population        : people at risk.
    climatology       : twelve monthly mean temperatures in degrees Celsius, January first. These
                        set the seasonal shape of transmission and should come from a long record
                        at the same place, typically a 30-year normal.
    anomaly           : twelve monthly departures from that climatology describing a reference warm
                        year, used by the warm scenarios. Zeros mean the warm scenarios reduce to
                        the climatology.
    weekly_imports    : fifty-two relative weights giving when in the year infected travellers
                        arrive. Scaled to sum to one; an empty tuple spreads them evenly.
    imports_per_year  : how many imported infections a year the scenarios assume.
    reference_cases   : the size of the outbreak the study observed, kept so that projections can
                        report the probability of repeating it. Zero drops that column.
    """

    population: float
    climatology: tuple[float, ...]
    anomaly: tuple[float, ...] = (0.0,) * 12
    weekly_imports: tuple[float, ...] = ()
    imports_per_year: float = 0.0
    reference_cases: int = 0

    def __post_init__(self) -> None:
        if len(self.climatology) != 12:
            raise ValueError(f"climatology needs 12 monthly means, got {len(self.climatology)}")
        if len(self.anomaly) != 12:
            raise ValueError(f"anomaly needs 12 monthly values, got {len(self.anomaly)}")
        if self.weekly_imports and len(self.weekly_imports) != 52:
            raise ValueError(f"weekly_imports needs 52 weights, got {len(self.weekly_imports)}")
        if self.population <= 0:
            raise ValueError("population must be positive")


def temperature(dates: pd.DatetimeIndex, setting: Setting, warm: bool = False, dT: float = 0.0) -> np.ndarray:
    """Daily temperature from the monthly climatology, interpolated through mid-month, plus dT.

    ``warm`` adds the setting's monthly anomalies, which is how the "as warm as the reference year"
    scenarios are built. Anchors start in December of the previous year so that January is
    interpolated rather than extrapolated.
    """
    clim = {m: float(v) for m, v in enumerate(setting.climatology, start=1)}
    anom = {m: float(v) for m, v in enumerate(setting.anomaly, start=1)} if warm else {}
    d0 = pd.Timestamp(dates[0])
    anchors, vals = [], []
    t = pd.Timestamp(d0.year - 1, 12, 15)
    while t <= pd.Timestamp(dates[-1]) + pd.DateOffset(months=2):
        anchors.append((t - d0).days)
        vals.append(clim[t.month] + anom.get(t.month, 0.0) + dT)
        t += pd.DateOffset(months=1)
    x = np.array([(pd.Timestamp(d) - d0).days for d in dates], float)
    return np.interp(x, np.array(anchors, float), np.array(vals, float))


def forcing(dates: pd.DatetimeIndex, setting: Setting, warm: bool = False, dT: float = 0.0, dt: float = DT) -> dict:
    Td = temperature(dates, setting, warm, dT)
    t = np.arange(0, len(Td), dt)
    a, b, c, pdr, mu, K = tm.vector_traits(np.interp(t, np.arange(len(Td)), Td))
    k_rel = K / tm.K_MAX
    return dict(a=a, b=b, c=c, pdr=pdr, mu=mu, k_rel=k_rel, dk_rel=np.gradient(k_rel, dt), n_days=len(Td), dt=dt)


@njit(cache=True)
def _simulate(
    a,
    b,
    c,
    pdr,
    mu,
    k_rel,
    dk_rel,
    imp_rate,
    m0,
    phi,
    theta,
    trigger,
    lag_days,
    ramp_days,
    rho,
    s0,
    n_days,
    dt,
    seed,
    bscale,
    inject_step,
    inject_n,
    reset_period_days,
    n_h,
    sigma,
    gamma,
):
    np.random.seed(seed)
    n = a.shape[0]
    no_imports = True
    for q in range(n):
        if imp_rate[q] > 0.0:
            no_imports = False
            break
    per_day = int(round(1.0 / dt))
    S = np.int64(round(s0 * n_h))
    E1 = np.int64(0)
    E2 = np.int64(0)
    I = np.int64(0)
    onsets = np.zeros(n_days)
    reported = np.zeros(n_days)
    cum_onsets = 0.0
    cum_reported = 0.0
    imported_now = np.int64(0)
    n_imported = 0
    trig_count = 0.0
    period = 0
    tc = -1.0
    Sv = np.int64(round(m0 * k_rel[0] * n_h))
    Ev1 = np.int64(0)
    Ev2 = np.int64(0)
    Ev3 = np.int64(0)
    Iv = np.int64(0)
    pE = 1.0 - np.exp(-sigma * dt)
    pG = 1.0 - np.exp(-gamma * dt)
    for i in range(n):
        day = i // per_day
        if reset_period_days > 0.0:
            p_now = int((i * dt) // reset_period_days)
            if p_now != period:
                period = p_now
                tc = -1.0
                trig_count = 0.0
        u = 0.0
        du = 0.0
        if tc >= 0.0:
            tt = i * dt - tc
            if tt > 0.0:
                u = theta * (tt / ramp_days if tt < ramp_days else 1.0)
                if tt < ramp_days:
                    du = theta / ramp_days
        m_now = max(m0 * k_rel[i] * (1.0 - u), 1e-12)
        dm = m0 * ((1.0 - u) * dk_rel[i] - k_rel[i] * du)
        mu_total = mu[i] + (-dm / m_now if dm < 0.0 else 0.0)

        arrivals_mean = phi * imp_rate[i] * dt
        if arrivals_mean > 0.0:
            arr = np.random.poisson(arrivals_mean)
            imported_now += arr
            n_imported += arr
        if inject_n > 0 and i == inject_step:
            imported_now += inject_n
            n_imported += inject_n
        if imported_now > 0:
            imported_now -= np.random.binomial(imported_now, pG)

        p_inf = 1.0 - np.exp(-a[i] * b[i] * bscale[i] * Iv / n_h * dt)
        new_e1 = np.random.binomial(S, p_inf) if S > 0 and p_inf > 0.0 else 0
        e1_e2 = np.random.binomial(E1, pE) if E1 > 0 else 0
        e2_i = np.random.binomial(E2, pE) if E2 > 0 else 0
        i_r = np.random.binomial(I, pG) if I > 0 else 0

        pv = 1.0 - np.exp(-a[i] * c[i] * bscale[i] * (I + imported_now) / n_h * dt)
        new_ev = np.random.binomial(Sv, pv) if Sv > 0 and pv > 0.0 else 0
        pk = 1.0 - np.exp(-3.0 * pdr[i] * dt)
        v12 = np.random.binomial(Ev1, pk) if Ev1 > 0 else 0
        v23 = np.random.binomial(Ev2, pk) if Ev2 > 0 else 0
        v3i = np.random.binomial(Ev3, pk) if Ev3 > 0 else 0
        pd_ = 1.0 - np.exp(-mu_total * dt)
        d_sv = np.random.binomial(Sv, pd_) if Sv > 0 else 0
        d_e1 = np.random.binomial(Ev1, pd_) if Ev1 > 0 else 0
        d_e2 = np.random.binomial(Ev2, pd_) if Ev2 > 0 else 0
        d_e3 = np.random.binomial(Ev3, pd_) if Ev3 > 0 else 0
        d_iv = np.random.binomial(Iv, pd_) if Iv > 0 else 0
        births_mean = (mu[i] * m_now + max(dm, 0.0)) * n_h * dt
        births = np.random.poisson(births_mean) if births_mean > 0.0 else 0

        S -= new_e1
        E1 += new_e1 - e1_e2
        E2 += e1_e2 - e2_i
        I += e2_i - i_r
        Sv = max(Sv + births - new_ev - d_sv, 0)
        Ev1 = max(Ev1 + new_ev - v12 - d_e1, 0)
        Ev2 = max(Ev2 + v12 - v23 - d_e2, 0)
        Ev3 = max(Ev3 + v23 - v3i - d_e3, 0)
        Iv = max(Iv + v3i - d_iv, 0)

        onsets[day] += e2_i
        cum_onsets += e2_i
        if e2_i > 0:
            rp = np.random.binomial(e2_i, rho)
            reported[day] += rp
            cum_reported += rp
        trig_count += e2_i
        if tc < 0.0 and trigger > 0.0 and trig_count >= trigger:
            tc = i * dt + lag_days
        if E1 + E2 + I + Ev1 + Ev2 + Ev3 + Iv + imported_now == 0:
            if inject_n > 0 and no_imports and i > inject_step:
                break
    peak = 0
    peak_value = -1.0
    for d in range(n_days):
        if onsets[d] > peak_value:
            peak_value = onsets[d]
            peak = d
    return onsets, reported, cum_onsets, peak, cum_reported, n_imported


def simulate_season(
    fc: dict,
    rt_max: float,
    phi: float,
    theta: float,
    imports_daily: np.ndarray,
    seed: int,
    population: float,
    rho: float = 0.1,
    s0: float = 1.0,
    policy: str = "as_observed",
    bscale=None,
    inject_day: int = -1,
    inject_n: int = 0,
    reset_period_days: float = 0.0,
) -> dict:
    cfg = CONTROL_POLICIES[policy]
    dt = fc["dt"]
    n = fc["a"].shape[0]
    day_index = np.minimum(np.floor(np.arange(0, fc["n_days"], dt)).astype(np.int64), fc["n_days"] - 1)
    onsets, reported, cum_on, peak, cum_rep, n_imp = _simulate(
        fc["a"],
        fc["b"],
        fc["c"],
        fc["pdr"],
        fc["mu"],
        fc["k_rel"],
        fc["dk_rel"],
        np.asarray(imports_daily, float)[day_index],
        tm.m0_from_rtmax(rt_max),
        phi,
        theta if cfg["use_theta"] else 0.0,
        cfg["trigger"],
        cfg["lag"],
        cfg["ramp"],
        rho,
        s0,
        fc["n_days"],
        dt,
        int(seed),
        np.ones(n) if bscale is None else np.asarray(bscale, float),
        int(round(inject_day / dt)) if inject_day >= 0 else -1,
        int(inject_n),
        float(reset_period_days),
        float(population),
        tm.SIGMA,
        tm.GAMMA,
    )
    return dict(
        onsets=onsets,
        reported=reported,
        cumulative_onsets=cum_on,
        peak_day=peak,
        cumulative_reported=cum_rep,
        n_imported=n_imp,
    )


def import_profile(dates: pd.DatetimeIndex, setting: Setting) -> np.ndarray:
    """Relative daily import pressure over ``dates``, summing to one.

    The weekly weights are smoothed with a 5-week moving average and floored at 2% of their maximum,
    so that an introduction out of season stays possible but unlikely. A setting with no weekly
    weights spreads importation evenly through the year.
    """
    if not setting.weekly_imports:
        return np.full(len(dates), 1.0 / len(dates))
    w = np.zeros(53)
    w[1:] = np.maximum(np.asarray(setting.weekly_imports, float), 0.0)
    w[1:] = np.maximum(np.convolve(w[1:], np.ones(5) / 5, mode="same"), 0.0)
    w[1:] = np.maximum(w[1:], 0.02 * w[1:].max())
    week = np.minimum((pd.DatetimeIndex(dates).dayofyear - 1) // 7 + 1, 52)
    r = w[week]
    return r / r.sum()


# --------------------------------------------------------------------------- parallel execution
#
# Each experiment draws its random numbers from a seed that is a pure function of the work unit and
# the posterior draw index j, so a result never depends on the order the simulations run in or on
# how they are split across processes. ``workers`` therefore buys wall-clock time and changes no
# number; ``test_parallel_matches_serial`` pins that down.
#
# The cost of one simulation is wildly uneven: an introduction in January dies out in a few steps
# and the integrator leaves early, while one in September runs the full horizon with a large vector
# population and costs about 1400x as much. Work is therefore split by (unit, chunk of draws)
# rather than by unit alone, so that no worker is left holding only the expensive end.

_FC_CACHE: dict = {}


def _cached_forcing(key: tuple) -> dict:
    """``forcing`` for a ``(first_date, last_date, setting, warm, dT)`` key, memoised per process.

    The setting is part of the key because a worker may be handed cells from more than one place in
    the same run, and because a frozen `Setting` of tuples hashes cheaply.
    """
    if key not in _FC_CACHE:
        first, last, setting, warm, d_t = key
        _FC_CACHE[key] = forcing(pd.date_range(first, last, freq="D"), setting, warm=warm, dT=d_t)
    return _FC_CACHE[key]


def _chunks(n: int, workers: int) -> list[tuple[int, int]]:
    """Split ``n`` draws into (start, stop) slices: one slice when serial, several per worker else."""
    size = n if workers <= 1 else max(1, n // (8 * workers))
    return [(j0, min(j0 + size, n)) for j0 in range(0, n, size)]


def _map(fn, tasks: list, workers: int) -> list:
    """Apply ``fn`` to every task, in this process when ``workers`` is 1.

    ``forkserver`` rather than ``fork``: the parent holds numba and BLAS threads, and forking a
    multi-threaded process can inherit a held lock and deadlock the child. Workers re-import the
    package and load the njit functions from their on-disk cache, which costs a few seconds once.
    """
    if workers <= 1:
        return [fn(t) for t in tasks]
    with mp.get_context("forkserver").Pool(workers) as pool:
        return pool.map(fn, tasks, chunksize=1)


# ------------------------------------------------------------------------------------------- E1
def _e1_chunk(task: tuple) -> tuple:
    """One week of E1 for a block of draws: total infections and total reported cases from the chain.

    Both are returned because the two are not interchangeable and the thresholds in the paper are
    quoted in reported cases. With a reporting ratio of 0.1 a chain of 25 infections shows up as two
    or three reported cases, so a threshold applied to infections is a tenth as demanding as the same
    number applied to reports.
    """
    key, policy, s0, horizon_days, seed, week, j0, draws = task
    setting = key[2]
    fc = _cached_forcing(key)
    no_imports = np.zeros(fc["n_days"])
    day = (week - 1) * 7 + 3
    onsets = np.zeros(len(draws))
    reported = np.zeros(len(draws))
    for i, (rt, phi, theta) in enumerate(draws):
        res = simulate_season(
            fc,
            rt,
            phi,
            theta,
            no_imports,
            seed + week * 10000 + j0 + i,
            population=setting.population,
            s0=s0,
            policy=policy,
            inject_day=day,
            inject_n=1,
        )
        window = slice(day, day + horizon_days)
        onsets[i] = res["onsets"][window].sum()
        reported[i] = res["reported"][window].sum()
    return week, j0, onsets, reported


def _e1_row(week: int, totals: np.ndarray, reported: np.ndarray) -> dict:
    """Establishment probabilities for week ``week``, in both infections and reported cases.

    The ``_infections`` fields are the original ones and keep their names so earlier output stays
    comparable. The ``_reported`` fields are the ones to quote next to the outbreak definition in the
    paper, which counts reported cases.
    """
    est = totals >= 25
    est_rep = reported >= 25
    return {
        "week": week,
        "p_any_local_pct": round(100 * float((totals >= 1).mean()), 1),
        "p_ge25_pct": round(100 * float(est.mean()), 1),
        "p_ge100_pct": round(100 * float((totals >= 100).mean()), 1),
        "median_size_if_established": round(float(np.median(totals[est])), 1) if est.any() else 0.0,
        "p_any_reported_pct": round(100 * float((reported >= 1).mean()), 1),
        "p_ge25_reported_pct": round(100 * float(est_rep.mean()), 1),
        "p_ge50_reported_pct": round(100 * float((reported >= 50).mean()), 1),
        "median_reported_if_established": (round(float(np.median(reported[est])), 1) if est.any() else 0.0),
    }


def window_of_vulnerability(
    params: list[tuple],
    s0: float,
    setting: Setting,
    year: int,
    warm: bool = True,
    policy: str = "as_observed",
    horizon_days: int = 365,
    seed: int = 700000,
    workers: int = 1,
) -> list[dict]:
    """E1: one imported infection arrives in week w of ``year`` and nothing else is imported.

    The answer is the probability that this single introduction grows into something, week by week,
    which is the calendar a surveillance team actually works to. The horizon runs into the following
    year so that a late introduction is followed for a full season rather than cut off in December.
    """
    key = (f"{year}-01-01", f"{year + 1}-12-31", setting, warm, 0.0)
    tasks = [
        (key, policy, s0, horizon_days, seed, week, j0, params[j0:j1])
        for week in range(1, 53)
        for j0, j1 in _chunks(len(params), workers)
    ]
    totals = {week: np.zeros(len(params)) for week in range(1, 53)}
    reported = {week: np.zeros(len(params)) for week in range(1, 53)}
    for week, j0, vals, reps in _map(_e1_chunk, tasks, workers):
        totals[week][j0 : j0 + len(vals)] = vals
        reported[week][j0 : j0 + len(reps)] = reps
    return [_e1_row(week, totals[week], reported[week]) for week in range(1, 53)]


# ------------------------------------------------------------------------------------------- E2
def _e2_cells() -> list[tuple]:
    """The climate x importation x policy cells of E2, in the order that fixes their seeds.

    Every policy is run in the cell that repeats the reference year at its observed importation,
    because that is the comparison a public-health team asks for. The other cells keep the observed
    response only, which holds the grid to a size that finishes overnight.
    """
    climates = [
        ("climatology", False, 0.0),
        ("as warm as the reference year", True, 0.0),
        ("climatology +1 C", False, 1.0),
        ("climatology +2 C", False, 2.0),
    ]
    cells = []
    for c_label, warm, d_t in climates:
        for mult in (0.5, 1.0, 2.0):
            policies = list(CONTROL_POLICIES) if (mult == 1.0 and warm) else ["as_observed"]
            for policy in policies:
                cells.append((c_label, warm, d_t, mult, policy))
    return cells


def _e2_chunk(task: tuple) -> tuple:
    key, mult, policy, s0, seed, k, j0, draws = task
    setting = key[2]
    fc = _cached_forcing(key)
    shape = import_profile(pd.date_range(key[0], key[1], freq="D"), setting)
    imports = shape * setting.imports_per_year * mult
    rep, peak = np.zeros(len(draws)), np.zeros(len(draws))
    for i, (rt, phi, theta) in enumerate(draws):
        res = simulate_season(
            fc,
            rt,
            phi,
            theta,
            imports,
            seed + j0 + i + 7919 * (k + 1),
            population=setting.population,
            s0=s0,
            policy=policy,
        )
        rep[i], peak[i] = res["cumulative_reported"], res["peak_day"]
    return k, j0, rep, peak


def next_season(
    params: list[tuple], s0: float, setting: Setting, year: int, seed: int = 900000, workers: int = 1
) -> list[dict]:
    """E2: one whole season of ``year`` across climate x importation x policy."""
    cells = _e2_cells()
    tasks = [
        ((f"{year}-01-01", f"{year}-12-31", setting, warm, d_t), mult, policy, s0, seed, k, j0, params[j0:j1])
        for k, (_, warm, d_t, mult, policy) in enumerate(cells)
        for j0, j1 in _chunks(len(params), workers)
    ]
    rep = {k: np.zeros(len(params)) for k in range(len(cells))}
    peak = {k: np.zeros(len(params)) for k in range(len(cells))}
    for k, j0, r, p in _map(_e2_chunk, tasks, workers):
        rep[k][j0 : j0 + len(r)] = r
        peak[k][j0 : j0 + len(p)] = p
    out = []
    for k, (c_label, _, _, mult, policy) in enumerate(cells):
        r, p = rep[k], peak[k]
        big = r >= 50
        row = {
            "climate": c_label,
            "imports": f"x{mult:g}",
            "policy": policy,
            "p_ge10_pct": round(100 * float((r >= 10).mean()), 1),
            "p_ge50_pct": round(100 * float(big.mean()), 1),
            "p_ge200_pct": round(100 * float((r >= 200).mean()), 1),
            "reported_median": round(float(np.median(r)), 1),
            "reported_p95": round(float(np.percentile(r, 95)), 1),
            "peak_week_median_if_outbreak": round(float(np.median(p[big] / 7 + 1)), 1) if big.any() else None,
        }
        if setting.reference_cases:
            ref = setting.reference_cases
            row[f"p_ge{ref}_pct"] = round(100 * float((r >= ref).mean()), 1)
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------- E3
_E3_SCENARIOS = [
    ("climatology, reactive", False, "as_observed"),
    ("as warm as the reference year, reactive", True, "as_observed"),
    ("climatology, no control", False, "no_control"),
]


def _e3_chunk(task: tuple) -> tuple:
    key, policy, s0, seed, k, j0, draws, year0, n_years = task
    setting = key[2]
    fc = _cached_forcing(key)
    dates = pd.date_range(key[0], key[1], freq="D")
    imports = import_profile(dates, setting) * setting.imports_per_year * len(dates) / 365.25
    years = pd.DatetimeIndex(dates).year
    yearly = np.zeros((len(draws), n_years))
    for i, (rt, phi, theta) in enumerate(draws):
        res = simulate_season(
            fc,
            rt,
            phi,
            theta,
            imports,
            seed + j0 + i + 104729 * k,
            population=setting.population,
            s0=s0,
            policy=policy,
            reset_period_days=365.0,
        )
        yearly[i] = [res["reported"][years == y].sum() for y in range(year0, year0 + n_years)]
    return k, j0, yearly


def multi_year(
    params: list[tuple],
    s0: float,
    setting: Setting,
    year0: int,
    n_years: int = 4,
    seed: int = 1300000,
    workers: int = 1,
) -> dict:
    """E3: ``n_years`` seasons from ``year0`` simulated continuously, one susceptible pool.

    Infections in one season leave immunity behind for the next, which a run of single seasons
    cannot represent. Reactive control re-arms every year, as a surveillance system does.
    """
    span = (f"{year0}-01-01", f"{year0 + n_years - 1}-12-31")
    tasks = [
        ((span[0], span[1], setting, warm, 0.0), policy, s0, seed, k, j0, params[j0:j1], year0, n_years)
        for k, (_, warm, policy) in enumerate(_E3_SCENARIOS)
        for j0, j1 in _chunks(len(params), workers)
    ]
    grids = {k: np.zeros((len(params), n_years)) for k in range(len(_E3_SCENARIOS))}
    for k, j0, block in _map(_e3_chunk, tasks, workers):
        grids[k][j0 : j0 + len(block)] = block
    out = {}
    for k, (label, _, _) in enumerate(_E3_SCENARIOS):
        yearly = grids[k]
        n_big = (yearly >= 50).sum(1)
        out[label] = {
            "years": list(range(year0, year0 + n_years)),
            "p_any_outbreak_year_pct": round(100 * float((n_big >= 1).mean()), 1),
            "expected_outbreak_years": round(float(n_big.mean()), 2),
            "p_ge50_by_year_pct": [round(100 * float((yearly[:, i] >= 50).mean()), 1) for i in range(n_years)],
        }
    return out
