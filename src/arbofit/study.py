"""A study description read from a YAML file: the one place anything specific to a place lives.

The model underneath describes mosquitoes and a virus, and says nothing about any particular
county. A `Study` holds what changes between settings: the population, the window of the season,
where the input series live and how their columns are named, the priors, and the sampler
settings. Everything else in the package takes a `Study` and knows nothing about where the data
came from.

Three series are needed, and only the first two are compulsory:

reports      Surveillance counts of locally acquired cases, by report date. Either the new cases in
             each report or a running total; `cumulative: true` says which.
temperature  Mean temperature at the same place. Daily, weekly or monthly; anything coarser than
             daily is interpolated onto the integration grid. The model is driven by temperature
             through laboratory trait curves, so this has to be ambient air temperature in degrees
             Celsius, not an anomaly and not a station index.
imports      Travel-associated cases, by report date. Without it the model has no way to seed the
             epidemic and will attribute the whole season to a single unexplained introduction, so
             it is strongly recommended; leaving it out sets importation to zero.

A minimal file:

    name: my_county_2027
    location: Somewhere County
    population: 850000
    season: {start: 2027-05-01, end: 2027-12-31}
    data:
      reports:     {path: data/local_cases.csv, date: week_end, value: cases}
      temperature: {path: data/temperature_daily.csv, date: date, value: tmean}
      imports:     {path: data/travel_cases.csv, date: week_end, value: cases}

`Study.validate()` reports what is wrong with a file and with the data it points at, rather than
failing halfway through a four-hour fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .mechanistic import calibration as cal
from .mechanistic import multiseason as ms
from .mechanistic import stochastic as st
from .mechanistic import transmission as tm


class StudyError(ValueError):
    """A configuration or input-data problem that the user has to fix."""


def _to_datetime(column: pd.Series, path: Path) -> pd.Series:
    """Parse a date column, accepting plain dates and timestamps in the same file.

    A weekly mean belongs at the middle of its week, which is half past midday when the week has an
    odd number of days, so a file can legitimately mix "2026-07-15" with "2026-07-15T12:00:00".
    Pandas needs to be told that; without the ISO8601 format it rejects the mixture.
    """
    for fmt in ("ISO8601", "mixed"):
        try:
            return pd.to_datetime(column, format=fmt)
        except (ValueError, TypeError):
            continue
    raise StudyError(f"{path.name}: cannot read '{column.name}' as dates")


@dataclass
class SeriesSpec:
    """Where one input series lives and how to read it."""

    path: Path
    date: str = "date"
    value: str = "cases"
    cumulative: bool = False
    daily: bool = False
    separator: str = ","

    @classmethod
    def from_dict(cls, d: dict[str, Any], root: Path, what: str) -> SeriesSpec:
        if "path" not in d:
            raise StudyError(f"data.{what} needs a 'path'")
        return cls(
            path=(root / str(d["path"])).resolve(),
            date=str(d.get("date", "date")),
            value=str(d.get("value", "cases")),
            cumulative=bool(d.get("cumulative", False)),
            daily=bool(d.get("daily", False)),
            separator=str(d.get("separator", ",")),
        )

    def read(self) -> pd.DataFrame:
        """Return a two-column frame (date, value), sorted, with the cumulative form differenced."""
        if not self.path.exists():
            raise StudyError(f"{self.path} does not exist")
        df = pd.read_csv(self.path, sep=self.separator)
        for col in (self.date, self.value):
            if col not in df.columns:
                raise StudyError(f"{self.path.name} has no column '{col}' (it has {list(df.columns)})")
        out = pd.DataFrame({"date": _to_datetime(df[self.date], self.path), "value": pd.to_numeric(df[self.value])})
        out = out.dropna().sort_values("date").reset_index(drop=True)
        if out.empty:
            raise StudyError(f"{self.path.name} has no usable rows")
        if self.cumulative:
            if (out.value.diff().dropna() < 0).any():
                raise StudyError(f"{self.path.name} is declared cumulative but goes down")
            out["value"] = np.diff(np.r_[0.0, out.value.to_numpy(float)])
        return out


@dataclass
class HistorySpec:
    """Where the record of earlier seasons lives: one row per year, counts in two columns.

    This is what turns a single-season fit into the question that matters, which is whether the
    season under study was unusual. Each past year needs how many locally acquired cases it
    recorded and how many infected travellers arrived; neither has to be large, and years with
    zero local cases are the informative ones.
    """

    path: Path
    year: str = "year"
    local: str = "local"
    imported: str = "imported"
    separator: str = ","

    @classmethod
    def from_dict(cls, d: dict[str, Any], root: Path) -> HistorySpec:
        if "path" not in d:
            raise StudyError("data.history needs a 'path'")
        return cls(
            path=(root / str(d["path"])).resolve(),
            year=str(d.get("year", "year")),
            local=str(d.get("local", "local")),
            imported=str(d.get("imported", "imported")),
            separator=str(d.get("separator", ",")),
        )

    def read(self) -> pd.DataFrame:
        if not self.path.exists():
            raise StudyError(f"{self.path} does not exist")
        df = pd.read_csv(self.path, sep=self.separator)
        for col in (self.year, self.local, self.imported):
            if col not in df.columns:
                raise StudyError(f"{self.path.name} has no column '{col}' (it has {list(df.columns)})")
        out = pd.DataFrame(
            {
                "year": pd.to_numeric(df[self.year]).astype(int),
                "local": pd.to_numeric(df[self.local]).astype(float),
                "imported": pd.to_numeric(df[self.imported]).astype(float),
            }
        )
        return out.dropna().sort_values("year").set_index("year")


@dataclass
class DelaySpec:
    """The onset-to-report delay, as a gamma distribution with its own uncertainty.

    The model convolves reported onsets with this delay to get expected reports, so it has to come
    from somewhere. With a reporting triangle, `scripts/02_nowcast.py` estimates it and its bootstrap
    standard errors. Otherwise it is set here, and a sensible
    starting point is the mean and standard deviation of (report date minus onset date) in whatever
    line list exists, with standard errors from the same sample. If `mean_se` and `sd_se` are left
    out they default to a tenth of the value, which is loose enough not to drive the fit.
    """

    mean: float
    sd: float
    mean_se: float | None = None
    sd_se: float | None = None

    def prior(self) -> cal.DelayPrior:
        return cal.DelayPrior(
            mean=self.mean,
            sd=self.sd,
            mean_se=self.mean_se if self.mean_se is not None else 0.1 * self.mean,
            sd_se=self.sd_se if self.sd_se is not None else 0.1 * self.sd,
        )


@dataclass
class McmcSpec:
    walkers: int = 64
    steps: int = 30000
    burn_fraction: float = 0.4
    thin: int = 10
    seed: int = 1
    processes: int = 1


@dataclass
class ControlSpec:
    """How a reactive vector-control response is assumed to work in projections.

    These are the three numbers that decide when control starts in a simulated season: the number of
    cumulative reported cases that triggers it, how long detection and decision take, and how long
    the ramp from no control to full control lasts. They do not affect the fit to an observed season,
    where the timing of control is estimated.
    """

    threshold_cases: int = 30
    detection_lag_days: int = 14
    ramp_days: int = 21


@dataclass
class Study:
    name: str
    location: str
    population: float
    season_start: pd.Timestamp
    season_end: pd.Timestamp
    reports: SeriesSpec
    temperature: SeriesSpec
    imports: SeriesSpec | None = None
    history: HistorySpec | None = None
    monthly_temperature: SeriesSpec | None = None
    weekly_history: SeriesSpec | None = None
    climatology_years: tuple[int, int] | None = None
    s0: float = 1.0
    reporting_ratio: float = 0.1
    delay: DelaySpec | None = None
    priors: cal.Priors = field(default_factory=cal.Priors)
    mcmc: McmcSpec = field(default_factory=McmcSpec)
    control: ControlSpec = field(default_factory=ControlSpec)
    output_dir: Path = Path("results")
    source: Path | None = None

    # ------------------------------------------------------------------------------- construction
    @classmethod
    def from_yaml(cls, path: str | Path) -> Study:
        path = Path(path).resolve()
        if not path.exists():
            raise StudyError(f"{path} does not exist")
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise StudyError(f"{path.name} does not contain a mapping")
        root = path.parent
        for key in ("name", "population", "season", "data"):
            if key not in raw:
                raise StudyError(f"{path.name} is missing '{key}'")
        season = raw["season"]
        data = raw["data"]
        if "reports" not in data or "temperature" not in data:
            raise StudyError("data needs at least 'reports' and 'temperature'")

        priors = cal.Priors(**{k: tuple(v) for k, v in (raw.get("priors") or {}).items()})
        return cls(
            name=str(raw["name"]),
            location=str(raw.get("location", raw["name"])),
            population=float(raw["population"]),
            season_start=pd.Timestamp(season["start"]),
            season_end=pd.Timestamp(season["end"]),
            reports=SeriesSpec.from_dict(data["reports"], root, "reports"),
            temperature=SeriesSpec.from_dict(data["temperature"], root, "temperature"),
            imports=SeriesSpec.from_dict(data["imports"], root, "imports") if "imports" in data else None,
            history=HistorySpec.from_dict(data["history"], root) if "history" in data else None,
            weekly_history=(
                SeriesSpec.from_dict(data["weekly_history"], root, "weekly_history")
                if "weekly_history" in data
                else None
            ),
            monthly_temperature=(
                SeriesSpec.from_dict(data["monthly_temperature"], root, "monthly_temperature")
                if "monthly_temperature" in data
                else None
            ),
            climatology_years=(tuple(int(y) for y in raw["climatology_years"]) if "climatology_years" in raw else None),
            s0=float(raw.get("s0", 1.0)),
            reporting_ratio=float(raw.get("reporting_ratio", 0.1)),
            delay=DelaySpec(**raw["delay"]) if "delay" in raw else None,
            priors=priors,
            mcmc=McmcSpec(**(raw.get("mcmc") or {})),
            control=ControlSpec(**(raw.get("control") or {})),
            output_dir=(root / str(raw.get("output_dir", "results"))).resolve(),
            source=path,
        )

    # ------------------------------------------------------------------------------------ the grid
    @property
    def n_days(self) -> int:
        return (self.season_end - self.season_start).days + 1

    def _days_since_start(self, dates: pd.Series) -> np.ndarray:
        return ((pd.to_datetime(dates) - self.season_start).dt.total_seconds() / 86400).to_numpy()

    def temperature_grid(self, shift: float = 0.0) -> np.ndarray:
        """Temperature on the integration grid, linearly interpolated from whatever was supplied.

        Values outside the span of the input are held at the nearest observation, which is what
        numpy's interp does. A season that runs past the end of the temperature record therefore
        continues at the last observed value; `validate` warns when that stretch is long.
        """
        df = self.temperature.read()
        xs = self._days_since_start(df.date)
        grid = np.arange(0, self.n_days, tm.DT)
        return np.interp(grid, xs, df.value.to_numpy(float)) + shift

    def imports_grid(self) -> np.ndarray:
        """Daily imported cases; zeros if none supplied.

        With `daily: true` the file already has one row per day and is read straight onto the grid.
        Otherwise each report is spread evenly over the days since the previous one, which is the
        right thing to do with a weekly or monthly series: the cases in a report arrived at some
        unknown point in the interval it covers, and spreading them makes no claim about when.
        """
        out = np.zeros(self.n_days)
        if self.imports is None:
            return out
        df = self.imports.read()
        if self.imports.daily:
            days = np.rint(self._days_since_start(df.date)).astype(int)
            inside = (days >= 0) & (days < self.n_days)
            out[days[inside]] = df.value.to_numpy(float)[inside]
            return out
        days = np.rint(self._days_since_start(df.date)).astype(int)
        starts = np.r_[0, days[:-1] + 1]
        for start, end, value in zip(starts, days, df.value.to_numpy(float), strict=True):
            lo, hi = max(int(start), 0), min(int(end) + 1, self.n_days)
            if hi > lo:
                out[lo:hi] += value / (hi - lo)
        return out

    def report_series(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(label, time in days since the season start, new cases) for the calibration."""
        df = self.reports.read()
        times = self._days_since_start(df.date) + 0.5
        return df.date.dt.strftime("%Y-%m-%d").to_numpy(), times, df.value.to_numpy(float)

    def season(self, shift: float = 0.0, m_floor: float = 0.0) -> tm.Season:
        return tm.Season(
            temperature=self.temperature_grid(shift),
            imports=self.imports_grid(),
            population=self.population,
            m_floor=m_floor,
        )

    def delay_prior(self) -> cal.DelayPrior:
        if self.delay is None:
            raise StudyError("no 'delay' block: the onset-to-report delay has to be given")
        return self.delay.prior()

    def calibration(self, delay: cal.DelayPrior | None = None, control: bool = True) -> cal.Calibration:
        return cal.Calibration(
            delay=self.delay_prior() if delay is None else delay,
            s0=self.s0,
            control=control,
            season=self.season(),
            reports=self.report_series(),
            priors=self.priors,
        )

    # ------------------------------------------------------------------- the place, for projections
    def monthly_record(self) -> pd.Series:
        """Mean temperature by calendar month, indexed "YYYY-MM".

        Taken from the monthly file when the study has one. Otherwise the daily or weekly series of
        the season itself is averaged by month, which covers the season and nothing before it, so
        only the single-season work can use it.
        """
        if self.monthly_temperature is not None:
            df = self.monthly_temperature.read()
        else:
            df = self.temperature.read()
        s = df.set_index("date").value
        return s.groupby(s.index.to_period("M")).mean().rename(lambda x: str(x))

    def climatology(self) -> tuple[float, ...]:
        """Twelve monthly mean temperatures, January first, averaged over every year on record.

        This is the seasonal shape the projections run on, so it should come from a long record:
        thirty years is the usual choice and anything under ten will carry the weather of the few
        years it contains into every future season. `validate` says so when the record is short.

        ``climatology_years`` in the study file restricts the average to a reference period, which
        is how to use a standard normal such as 1991 to 2020 while keeping later years in the file
        for the multi-season fit and for the anomalies.
        """
        s = self.monthly_record()
        if self.climatology_years:
            lo, hi = self.climatology_years
            years = pd.PeriodIndex(s.index, freq="M").year
            s = s[(years >= lo) & (years <= hi)]
            if s.empty:
                raise StudyError(f"no monthly temperature between {lo} and {hi}")
        months = pd.PeriodIndex(s.index, freq="M").month
        means = pd.Series(s.to_numpy(float)).groupby(months).mean()
        if len(means) < 12:
            missing = [m for m in range(1, 13) if m not in means.index]
            raise StudyError(
                f"the temperature record covers only {len(means)} calendar months and projections need "
                f"all twelve; nothing was found for month(s) {missing}. Point data.monthly_temperature "
                "at a longer record."
            )
        return tuple(float(means[m]) for m in range(1, 13))

    def anomaly(self, year: int | None = None) -> tuple[float, ...]:
        """How much warmer than the climatology one year was, month by month.

        The warm scenarios repeat this year rather than an abstract warming, which keeps the
        comparison concrete: this is what happens if the next season is as warm as the one you just
        lived through. Months the record does not cover come back as zero.
        """
        year = year or self.season_start.year
        clim = self.climatology()
        s = self.monthly_record()
        idx = pd.PeriodIndex(s.index, freq="M")
        out = [0.0] * 12
        for period, value in zip(idx, s.to_numpy(float), strict=True):
            if period.year == year:
                out[period.month - 1] = float(value) - clim[period.month - 1]
        return tuple(out)

    def weekly_import_weights(self) -> tuple[float, ...]:
        """When in the year infected travellers arrive, as 52 relative weights.

        Built from the study's own travel-case series. A study without one gets an empty tuple,
        which the projections read as "spread them evenly", and that is the honest reading: with no
        travel data there is nothing to say about when importation happens.
        """
        if self.imports is None:
            return ()
        df = self.imports.read()
        week = ((df.date.dt.dayofyear - 1) // 7 + 1).clip(upper=52)
        w = np.zeros(52)
        for wk, value in zip(week.to_numpy(int), df.value.to_numpy(float), strict=True):
            w[wk - 1] += max(value, 0.0)
        return tuple(float(v) for v in w) if w.sum() > 0 else ()

    def setting(self, reference_cases: int | None = None) -> st.Setting:
        """The place, packed into the object the projections carry into worker processes.

        ``reference_cases`` is the size of the outbreak to compare future seasons against, and
        defaults to the total this study observed.
        """
        observed = int(round(self.report_series()[2].sum()))
        # How many infected travellers arrive in a year. The history table counts a whole calendar
        # year and is the right number; the travel series only covers the season window, so it is
        # used only when there is no history to read.
        imports_per_year = 0.0
        if self.history is not None:
            history = self.history.read()
            year = int(self.season_start.year)
            if year in history.index:
                imports_per_year = float(history.loc[year, "imported"])
        if imports_per_year == 0.0 and self.imports is not None:
            imports_per_year = float(self.imports_grid().sum())
        return st.Setting(
            population=self.population,
            climatology=self.climatology(),
            anomaly=self.anomaly(),
            weekly_imports=self.weekly_import_weights(),
            imports_per_year=imports_per_year,
            reference_cases=observed if reference_cases is None else int(reference_cases),
        )

    def panel(self):
        """The weekly table the forecasting benchmark runs on.

        Needs ``data.weekly_history``: several years of weekly counts. The season's own reports
        describe one outbreak, and a forecaster scored on one outbreak has been scored on one
        number.
        """
        from .forecasting import panel  # noqa: PLC0415  (keeps the import cost off every study)

        return panel.build(self)

    def multiseason(self, hierarchical: bool = True, delay: cal.DelayPrior | None = None) -> ms.MultiSeason:
        """The same model fitted to every year in the history table at once.

        Needs ``data.history`` and ``data.monthly_temperature``: one gives the counts of earlier
        seasons, the other the temperature that drove them.
        """
        if self.history is None:
            raise StudyError("a multi-season fit needs 'data.history': one row per year of local and imported cases")
        if self.monthly_temperature is None:
            raise StudyError(
                "a multi-season fit needs 'data.monthly_temperature' covering every year in the history table"
            )
        labels, times, observed = self.report_series()
        return ms.MultiSeason(
            delay=self.delay_prior() if delay is None else delay,
            history=self.history.read(),
            monthly_temperature=self.monthly_record(),
            report_times=times,
            observed=observed,
            weeks=labels,
            fit_year=int(self.season_start.year),
            setting=self.setting(),
            climatology=self.climatology(),
            hierarchical=hierarchical,
            season_start_month=int(self.season_start.month),
        )

    # ---------------------------------------------------------------------------------- validation
    def validate(self) -> list[str]:
        """Everything wrong or suspicious about this study, as plain sentences. Empty means fine."""
        problems: list[str] = []
        if self.season_end <= self.season_start:
            problems.append("the season ends before it starts")
        if not 1e3 <= self.population <= 5e8:
            problems.append(f"a population of {self.population:,.0f} looks wrong")
        if not 0 < self.s0 <= 1:
            problems.append(f"s0 is {self.s0}; it is a fraction and must be in (0, 1]")
        if not 0 < self.reporting_ratio <= 1:
            problems.append(f"reporting_ratio is {self.reporting_ratio}; it must be in (0, 1]")

        try:
            labels, times, obs = self.report_series()
        except StudyError as exc:
            return problems + [str(exc)]
        if len(obs) < 5:
            problems.append(f"only {len(obs)} reports; the fit needs more than a handful")
        if (obs < 0).any():
            problems.append("some reports are negative; if the series is a running total set cumulative: true")
        if times.min() < 0 or times.max() > self.n_days:
            problems.append("some report dates fall outside the season window")

        try:
            temp = self.temperature.read()
        except StudyError as exc:
            return problems + [str(exc)]
        lo, hi = temp.value.min(), temp.value.max()
        if lo < -40 or hi > 55:
            problems.append(f"temperatures run from {lo:.1f} to {hi:.1f}; these should be degrees Celsius")
        if hi < 15:
            problems.append(f"the warmest temperature is {hi:.1f} °C, below the transmission threshold of 17.1 °C")
        gap = (self.season_end - temp.date.max()).days
        if gap > 14:
            problems.append(f"temperature stops {gap} days before the season ends and is held flat after that")

        if self.imports is None:
            problems.append("no imported cases: the epidemic has nothing to start it, so phi is unidentified")
        if self.delay is None:
            problems.append("no 'delay' block: give the mean and sd of the onset-to-report delay in days")
        elif not 0 < self.delay.mean < 60 or not 0 < self.delay.sd < 40:
            problems.append(f"a delay of {self.delay.mean} +/- {self.delay.sd} days looks wrong")
        if self.mcmc.walkers < 2 * len(cal.PARAMETERS):
            problems.append(f"{self.mcmc.walkers} walkers is too few for {len(cal.PARAMETERS)} parameters")
        if not 0 < self.mcmc.burn_fraction < 1:
            problems.append("mcmc.burn_fraction must be between 0 and 1")
        return problems

    def describe(self) -> str:
        lines = [
            f"study       {self.name}",
            f"location    {self.location}",
            f"population  {self.population:,.0f}",
            f"season      {self.season_start:%Y-%m-%d} to {self.season_end:%Y-%m-%d} ({self.n_days} days)",
            f"reports     {self.reports.path.name}",
            f"temperature {self.temperature.path.name}",
            f"imports     {self.imports.path.name if self.imports else '(none)'}",
            f"sampler     {self.mcmc.walkers} walkers x {self.mcmc.steps} steps, seed {self.mcmc.seed}",
            f"output      {self.output_dir}",
        ]
        return "\n".join(lines)
