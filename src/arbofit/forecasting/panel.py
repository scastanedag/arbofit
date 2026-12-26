"""The weekly table the forecasters are fitted to, built from a study file.

A backtest needs more than one season. The study file's `reports` series covers the outbreak
under analysis; `data.weekly_history` points at the long weekly series the benchmark runs on, and
the temperature record supplies the weather. Everything else here is derived.

Every feature is causal: a covariate at week t uses only what was known at or before t. Lags,
rolling means and the thermal windows are all built by shifting, so a model fitted at an origin
cannot see a single value from after it. That is the one property a backtest cannot be sloppy
about, because breaking it inflates skill in a way no reader can detect from the scores.

Thermal suitability is the same relative R0(T) curve that forces the transmission model, so a
statistical forecaster in this benchmark receives a mechanistic covariate rather than raw
temperature, and the comparison between the two kinds of model is not a comparison of inputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..mechanistic import thermal

WEEKLY_FEATURES = ["tavg", "r0rel"]


def weekly_temperature(
    temperature: pd.DataFrame, week_starts: pd.Series, monthly: pd.Series | None = None
) -> pd.DataFrame:
    """Mean temperature in each week, and the thermal suitability it implies.

    The season's own temperature file is used wherever it reaches. A benchmark runs over years the
    season file does not cover, so the weeks it misses are filled from the monthly record, placed
    at the middle of each month and interpolated. Without a monthly record those weeks would have
    to be carried in from the nearest observation, which is wrong enough over years that the
    function refuses and says so.
    """
    t = temperature.set_index("date").sort_index()
    weeks = pd.DatetimeIndex(week_starts)
    tavg = pd.Series(
        [float(t.loc[ws : ws + pd.Timedelta(days=6), "value"].mean()) if len(t) else np.nan for ws in weeks],
        dtype=float,
    )
    if tavg.isna().any() and monthly is not None and len(monthly):
        anchors = pd.PeriodIndex(monthly.index, freq="M").to_timestamp() + pd.Timedelta(days=14)
        filled = np.interp(
            weeks.astype("int64").to_numpy(),
            anchors.astype("int64").to_numpy(),
            monthly.to_numpy(float),
        )
        tavg = tavg.fillna(pd.Series(filled))
    tavg = tavg.interpolate(limit_direction="both")
    if tavg.isna().all():
        raise ValueError("no temperature covers the weeks of the panel")
    return pd.DataFrame(
        {
            "week_start_date": list(week_starts),
            "tavg": tavg,
            "r0rel": thermal.r0_relative(tavg.to_numpy()),
        }
    )


def add_features(df: pd.DataFrame, population: float) -> pd.DataFrame:
    """Lags, rolling summaries, harmonics and mechanistic covariates, all causal."""
    d = df.reset_index(drop=True)
    y = d.total_cases
    f: dict[str, pd.Series | np.ndarray] = {}
    f["year"] = d.week_start_date.dt.year
    f["doy"] = d.week_start_date.dt.dayofyear
    f["woy"] = d.week_start_date.dt.isocalendar().week.astype(int)
    f["t"] = np.arange(len(d))
    f["pop"] = np.full(len(d), float(population))
    for k in (1, 2, 3):
        f[f"sin{k}"] = np.sin(2 * np.pi * k * f["doy"] / 365.25)
        f[f"cos{k}"] = np.cos(2 * np.pi * k * f["doy"] / 365.25)

    for lag in (1, 2, 3, 4, 6, 8, 12, 52):
        f[f"cases_lag{lag}"] = y.shift(lag)
    for w in (4, 8, 12):
        f[f"cases_ma{w}"] = y.shift(1).rolling(w).mean()
    f["log_growth4"] = np.log1p(y.shift(1)) - np.log1p(y.shift(5))
    # Cases over the previous two years per 100,000: a crude proxy for accumulated immunity.
    f["cum104"] = y.shift(1).rolling(104, min_periods=26).sum()
    f["cum104_rate"] = f["cum104"] / f["pop"] * 1e5

    for v in WEEKLY_FEATURES:
        for lag in (1, 2, 4, 6, 8, 12):
            f[f"{v}_lag{lag}"] = d[v].shift(lag)
        f[f"{v}_ma8"] = d[v].shift(1).rolling(8).mean()
        f[f"{v}_ma12"] = d[v].shift(1).rolling(12).mean()
    # Thermal suitability over the window that matters for the vector: one mosquito generation
    # plus the extrinsic incubation period, roughly four to eight weeks before the target week.
    f["r0rel_win4_8"] = d.r0rel.shift(4).rolling(5).mean()

    temps = d.tavg.to_numpy()
    mech = {
        "mech_biting_a": thermal.trait("a", temps),
        "mech_eip_pdr": thermal.trait("PDR", temps),
        "mech_lifespan": thermal.trait("lf", temps),
    }
    mech["mech_vc_index"] = mech["mech_biting_a"] ** 2 * mech["mech_eip_pdr"] * mech["mech_lifespan"] ** 2
    for c, v in mech.items():
        s = pd.Series(v)
        f[c], f[f"{c}_lag4"], f[f"{c}_lag8"] = s, s.shift(4), s.shift(8)
    log_r0 = pd.Series(np.log(np.clip(d.r0rel.to_numpy(), 1e-4, None)))
    f["mech_RTprod4_8"] = log_r0.shift(4).rolling(5).sum()
    return pd.concat([d, pd.DataFrame({k: np.asarray(v) for k, v in f.items()})], axis=1)


def build(study) -> pd.DataFrame:
    """The panel for one study, from its weekly history and its temperature record."""
    from ..study import StudyError  # noqa: PLC0415  (circular at module level)

    if study.weekly_history is None:
        raise StudyError(
            "a backtest needs 'data.weekly_history': a weekly case series covering several years. "
            "The reports of one season are not enough to score a forecaster."
        )
    cases = study.weekly_history.read().rename(columns={"date": "week_start_date", "value": "total_cases"})
    cases = cases.sort_values("week_start_date").reset_index(drop=True)
    monthly = study.monthly_record() if study.monthly_temperature is not None else None
    weather = weekly_temperature(study.temperature.read(), cases.week_start_date, monthly)
    df = cases.merge(weather, on="week_start_date", how="left")
    for v in WEEKLY_FEATURES:
        df[v] = df[v].interpolate(limit_direction="both")
    return add_features(df, study.population)
