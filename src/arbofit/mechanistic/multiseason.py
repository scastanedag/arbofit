"""Joint calibration of the transmission model to every season on record.

The single-season calibration in ``calibration.py`` uses the reports of one outbreak. The quiet
years carry information that the outbreak curve cannot: a place that received imported infections
every year, in some years more of them than in the outbreak year, and had summers nearly as warm,
without local transmission taking hold. A model that explains the outbreak has to explain why
those seasons produced nothing.

The synthetic example in ``examples/synthetic_city`` is built to show this: twelve seasons that
import twenty-odd infections a year and record a handful of local cases, and one season that
records several hundred.

Model
-----
Each season runs from the study's start month to the end of the year on its own temperature and
importation forcing. The
transmission potential at the thermal optimum is

    R_T,max(y) = R_T,max * exp(eps_y),    eps_y = tau * z_y,    z_y ~ N(0, 1)

so ``eps_y`` captures everything that changes transmission between years and is not temperature
(vector abundance through rainfall and breeding sites, serotype, human behaviour). Two versions are fitted:

* ``pooled``: tau = 0, one transmission potential for all years (temperature and imports alone must
  explain the differences between seasons);
* ``hierarchical``: tau estimated with a half-normal(0.5) prior.

Observations: for 2026 the 15 weekly reports (negative binomial, gamma reporting delay, logistic vector
control, as in ``calibration.py``); for 2014-2025 the annual number of locally acquired cases
(negative binomial with the same size k, expected value rho x modelled infections in the season). No
reactive control is assumed before 2026, when local transmission never exceeded seven cases.

Forcing: monthly mean temperature linearly interpolated to the integration grid for every season,
2026 included, so that all seasons are treated alike; annual imported cases distributed within the year
with the 2026 seasonal import profile (sensitivity: uniform).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import arviz as az
import emcee
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from . import calibration as cal
from . import stochastic
from . import transmission as tm

DT_PAST = 1.0  # RK4 step for the annual seasons: season totals agree with dt = 0.5 d within 1%


def season_temperature(
    year: int,
    monthly: pd.Series,
    climatology: tuple[float, ...] | None = None,
    start_month: int = 5,
    dt: float = tm.DT,
) -> np.ndarray:
    """Temperature on the integration grid of one season, from a monthly record.

    ``monthly`` is indexed by month, either as a period or as a "YYYY-MM" string, and holds mean
    temperatures in degrees Celsius. Each value is placed at the middle of its month and the series
    is interpolated from there, which is enough for a model driven by month-scale thermal
    suitability. A season whose last months are not in the record yet is closed with
    ``climatology``, twelve long-run monthly means, so that an unfinished year can still be fitted.
    """
    mo = {str(k): float(v) for k, v in monthly.items()}
    start = pd.Timestamp(year=year, month=start_month, day=1)
    end = pd.Timestamp(year=year, month=12, day=31)
    xs, ys = [], []
    for m in pd.period_range(f"{year}-{start_month - 1:02d}", f"{year + 1}-01", freq="M"):
        if str(m) in mo:
            xs.append((m.to_timestamp() + pd.Timedelta(days=14) - start).days)
            ys.append(mo[str(m)])
    if not xs:
        raise ValueError(f"the monthly temperature record covers none of the {year} season")
    if climatology is not None:
        for mon, day in ((11, f"{year}-11-15"), (12, f"{year}-12-15"), (1, f"{year + 1}-01-15")):
            d = (pd.Timestamp(day) - start).days
            if d > max(xs):
                xs.append(d)
                ys.append(float(climatology[mon - 1]))
    n_days = (end - start).days + 1
    grid = np.arange(0, n_days, dt)
    return np.interp(grid, xs, ys)


def season_imports(
    year: int,
    annual: float,
    setting: stochastic.Setting | None = None,
    start_month: int = 5,
) -> np.ndarray:
    """Daily imported cases over one season, given how many arrived in the whole year.

    The annual count is spread over the year with the setting's import calendar, then cut to the
    season. Without a setting the arrivals are spread evenly, which is the honest default when a
    place has no travel-case series of its own.
    """
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    w = stochastic.import_profile(dates, setting) if setting else np.full(len(dates), 1.0 / len(dates))
    daily = annual * w
    return daily[dates >= pd.Timestamp(year=year, month=start_month, day=1)]


@dataclass
class MultiSeason:
    """One transmission model fitted to several seasons at once.

    The question it answers is whether the season under study needed something unusual, or whether
    the same transmission potential that explains the quiet years also explains it. Each past year
    contributes one number, the local cases it recorded, and each is driven by its own temperature
    and its own imported cases. The season under study contributes its weekly reports.

    With ``hierarchical`` the potential of year y is R_T,max x exp(tau z_y), so the years share a
    common level and are allowed to depart from it by an amount the data decide. With it off, one
    potential has to serve every year, which is the comparison that makes the point.

    history              : one row per year, indexed by year, with the columns named in
                           ``local_column`` and ``imported_column``.
    monthly_temperature  : monthly mean temperature, indexed "YYYY-MM", covering every year fitted.
    report_times         : end of each report of the season under study, in days from its start.
    observed             : new local cases in each of those reports.
    weeks                : the label of each report, used only for output.
    fit_year             : the year those weekly reports belong to.
    setting              : the place, used for its import calendar and nothing else here.
    climatology          : twelve monthly means used to close a season that is not over yet.
    """

    delay: cal.DelayPrior
    history: pd.DataFrame
    monthly_temperature: pd.Series
    report_times: np.ndarray
    observed: np.ndarray
    fit_year: int
    weeks: np.ndarray | None = None
    setting: stochastic.Setting | None = None
    climatology: tuple[float, ...] | None = None
    hierarchical: bool = True
    years: list = field(default_factory=list)
    local_column: str = "local"
    imported_column: str = "imported"
    season_start_month: int = 5
    past_reporting_factor: float = 1.0  # sensitivity: sporadic local cases under-ascertained before the outbreak

    def __post_init__(self):
        a = self.history
        if a.index.name != "year":
            a = a.set_index("year")
        for col in (self.local_column, self.imported_column):
            if col not in a.columns:
                raise ValueError(f"the history table has no column '{col}'; it has {list(a.columns)}")
        self.years = self.years or sorted(int(y) for y in a.index)
        if self.fit_year not in self.years:
            raise ValueError(f"the fitted year {self.fit_year} is not among the years {self.years}")
        self.annual = a
        self.past = [y for y in self.years if y != self.fit_year]
        self.past_obs = a.loc[self.past, self.local_column].to_numpy(float)
        self.seasons = {}
        for y in self.past:
            T = season_temperature(y, self.monthly_temperature, self.climatology, self.season_start_month, DT_PAST)
            imp = season_imports(y, float(a.loc[y, self.imported_column]), self.setting, self.season_start_month)
            self.seasons[y] = tm.Season(
                temperature=T, imports=imp, population=self.setting.population if self.setting else 1e6, dt=DT_PAST
            )
        # The fitted year: the same monthly forcing as the others, its own weekly reports.
        t_fit = season_temperature(
            self.fit_year, self.monthly_temperature, self.climatology, self.season_start_month, tm.DT
        )
        imp_fit = season_imports(
            self.fit_year, float(a.loc[self.fit_year, self.imported_column]), self.setting, self.season_start_month
        )
        self.seasons[self.fit_year] = tm.Season(
            temperature=t_fit, imports=imp_fit, population=self.setting.population if self.setting else 1e6
        )
        self.report_times = np.asarray(self.report_times, float)
        self.observed = np.asarray(self.observed, float)
        if self.weeks is None:
            self.weeks = np.arange(1, len(self.observed) + 1)
        self.n_z = len(self.years)
        self.names = ["log_rt_max", "log_phi", "logit_theta", "tc", "log_k", "delay_mean", "delay_sd"]
        if self.hierarchical:
            self.names += ["log_tau"] + [f"z_{y}" for y in self.years]
        self.ndim = len(self.names)

    # ------------------------------------------------------------------ parameters
    def unpack(self, p: np.ndarray) -> dict:
        out = dict(
            rt_max=float(np.exp(p[0])),
            phi=float(np.exp(p[1])),
            theta=float(special.expit(p[2])),
            tc=float(p[3]),
            k=float(np.exp(p[4])),
            delay_mean=float(p[5]),
            delay_sd=float(p[6]),
        )
        if self.hierarchical:
            tau = float(np.exp(p[7]))
            eps = tau * np.asarray(p[8:], float)
        else:
            tau, eps = 0.0, np.zeros(self.n_z)
        out["tau"] = tau
        out["eps"] = dict(zip(self.years, eps, strict=True))
        return out

    def log_prior(self, p: np.ndarray) -> float:
        log_r, log_phi, logit_th, tc, log_k, d_mu, d_sd = p[:7]
        if not (92 <= tc <= 170 and -1.0 < log_r < np.log(40) and 3 < d_mu < 40 and 1 < d_sd < 30):
            return -np.inf
        dp = self.delay
        lp = (
            stats.norm.logpdf(log_r, np.log(3), 1)
            + stats.norm.logpdf(log_phi, np.log(10), 1.5)
            + stats.norm.logpdf(log_k, np.log(20), 1.5)
            + stats.norm.logpdf(logit_th, 0, 1.5)
            + stats.norm.logpdf(d_mu, dp.mean, dp.mean_se)
            + stats.norm.logpdf(d_sd, dp.sd, dp.sd_se)
        )
        if self.hierarchical:
            log_tau = p[7]
            if not -6 < log_tau < 1.5:
                return -np.inf
            tau = np.exp(log_tau)
            lp += stats.halfnorm.logpdf(tau, scale=0.5) + log_tau  # Jacobian of tau = exp(log_tau)
            lp += stats.norm.logpdf(p[8:], 0, 1).sum()
        return float(lp)

    # ------------------------------------------------------------------ likelihood
    @staticmethod
    def _nb(y, mu, k):
        mu = np.clip(mu, 1e-8, None)
        return (
            special.gammaln(y + k)
            - special.gammaln(k)
            - special.gammaln(y + 1)
            + k * np.log(k / (k + mu))
            + y * np.log(mu / (k + mu))
        )

    def expected(self, p: np.ndarray) -> dict:
        q = self.unpack(p)
        rho = 0.1
        past_mu = np.empty(len(self.past))
        for i, y in enumerate(self.past):
            rt = q["rt_max"] * np.exp(q["eps"][y])
            sim = self.seasons[y].simulate(rt, q["phi"], 0.0, 150.0, rho=rho * self.past_reporting_factor)
            past_mu[i] = sim["reported_onsets"].sum()
        rt_fit = q["rt_max"] * np.exp(q["eps"][self.fit_year])
        sim = self.seasons[self.fit_year].simulate(rt_fit, q["phi"], q["theta"], q["tc"], rho=rho)
        kernel = tm.delay_kernel(q["delay_mean"], q["delay_sd"], self.report_times, self.seasons[self.fit_year].n_days)
        cum = kernel @ sim["reported_onsets"]
        weekly = np.diff(np.r_[0, cum])
        return dict(past=past_mu, weekly=weekly, sim_fit=sim, q=q)

    def pointwise_loglik(self, p: np.ndarray) -> np.ndarray:
        e = self.expected(p)
        k = e["q"]["k"]
        return np.r_[self._nb(self.past_obs, e["past"], k), self._nb(self.observed, e["weekly"], k)]

    def log_posterior(self, p: np.ndarray) -> float:
        lp = self.log_prior(p)
        if not np.isfinite(lp):
            return -np.inf
        ll = float(self.pointwise_loglik(p).sum())
        return lp + ll if np.isfinite(ll) else -np.inf

    # ------------------------------------------------------------------ fitting
    def start_point(self, single_map: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = np.array(single_map[:7], float)
        if self.hierarchical:
            x = np.r_[x, np.log(0.4), np.zeros(self.n_z)]
        return x

    def find_map(self, single_map: np.ndarray, seed: int = 3) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x0 = self.start_point(single_map, rng)
        best = None
        for i in range(4):
            xi = x0 + (0 if i == 0 else 0.1) * rng.standard_normal(len(x0))
            xi[3] = np.clip(xi[3], 95, 165)
            r = optimize.minimize(
                lambda x: -self.log_posterior(x), xi, method="Powell", options=dict(maxiter=20000, xtol=1e-3, ftol=1e-4)
            )
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
        return best.x

    def sampler(self, n_walkers: int, pool=None, backend=None) -> emcee.EnsembleSampler:
        return emcee.EnsembleSampler(n_walkers, self.ndim, self.log_posterior, pool=pool, backend=backend)

    def initial_walkers(self, centre: np.ndarray, n_walkers: int, seed: int = 5) -> np.ndarray:
        rng = np.random.default_rng(seed)
        centre = np.array(centre, float)
        centre[3] = np.clip(centre[3], 95.0, 167.0)  # keep the jittered walkers inside the prior support
        p0 = centre + 1e-2 * rng.standard_normal((n_walkers, self.ndim))
        return p0

    def sample(
        self,
        single_map: np.ndarray,
        n_walkers: int = 64,
        n_steps: int = 30000,
        burn: float = 0.4,
        thin: int = 10,
        seed: int = 11,
        moves=None,
    ) -> dict:
        """Run the sampler from a single-season fit and return the chain with its diagnostics.

        ``single_map`` is the parameter vector of a single-season fit of the same place, which is
        where the walkers start: the seven parameters they share are already in the right region,
        and only the season effects have to be found. Starting from scratch works and costs several
        times as many steps.

        The default moves are a differential-evolution pair rather than emcee's stretch move. With
        thirteen season effects the posterior is long and thin in those directions, and the stretch
        move crawls; the DE moves cross it.
        """
        rng = np.random.default_rng(seed)
        centre = self.find_map(single_map, seed=seed)
        p0 = self.initial_walkers(centre, n_walkers, seed=seed)
        moves = moves or [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
        sampler = emcee.EnsembleSampler(n_walkers, self.ndim, self.log_posterior, moves=moves)
        sampler.random_state = np.random.RandomState(seed).get_state()  # see Calibration.sample
        sampler.run_mcmc(p0, n_steps, progress=False)
        discard = int(burn * n_steps)
        chain = sampler.get_chain(discard=discard)
        flat = sampler.get_chain(discard=discard, thin=thin, flat=True)
        summary = cal.summarise_chain(chain, self.names)
        ll = np.array([self.pointwise_loglik(q) for q in flat[::2]])
        loo = az.loo(
            az.from_dict({"posterior": {"x": np.zeros((1, ll.shape[0]))}, "log_likelihood": {"y": ll[None]}}),
            pointwise=True,
        )
        del rng
        return dict(
            draws=flat,
            map_estimate=centre,
            names=list(self.names),
            summary=summary.to_dict(orient="index"),
            acceptance=float(np.mean(sampler.acceptance_fraction)),
            elpd_loo=float(loo.elpd),
            se_elpd_loo=float(loo.se),
            pointwise_loo_elpd=np.asarray(loo.elpd_i).round(3).tolist(),
            pareto_k_max=float(np.max(np.asarray(loo.pareto_k))),
            rhat_max=float(summary.r_hat.max()),
            ess_bulk_min=float(summary.ess_bulk.min()),
            n_draws=int(len(flat)),
        )

    def season_effects(self, draws: np.ndarray) -> dict:
        """Transmission potential of each season relative to an average one, with its interval."""
        out = {}
        for j, year in enumerate(self.years):
            if self.hierarchical:
                eps = np.exp(np.exp(draws[:, 7]) * draws[:, 8 + j])
            else:
                eps = np.ones(len(draws))
            lo, med, hi = np.percentile(eps, (2.5, 50, 97.5))
            out[str(year)] = [round(float(lo), 3), round(float(med), 3), round(float(hi), 3)]
        return out


__all__ = ["MultiSeason", "season_temperature", "season_imports", "DT_PAST"]
