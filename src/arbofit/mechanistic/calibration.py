"""Bayesian calibration of the transmission model to one season of case reports.

Parameters (sampled on unconstrained scales):

    log R_T,max      ~ N(log 3, 1)          transmission potential at the thermal optimum, no control
    log phi          ~ N(log 10, 1.5)       infectious-person-days per imported case / gamma
    logit theta      ~ N(0, 1.5)            maximum fractional reduction of vector abundance
    t_c              ~ U over tc_bounds    midpoint of the control ramp, days into the season
    log k            ~ N(log 20, 1.5)       negative-binomial size
    mu_d, sd_d       ~ N(estimate, SE)      onset-to-report delay, from the study file

Expected weekly reports are obtained by convolving modelled reported onsets with the gamma delay and
differencing the cumulative curve at the report dates. The posterior is sampled with the affine-
invariant ensemble sampler of Goodman & Weare (2010) as implemented in emcee; model comparison uses
PSIS-LOO (Vehtari, Gelman & Gabry 2017) and WAIC.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import arviz as az
import emcee
import numpy as np
from scipy import optimize, special, stats

from . import transmission as tm

PARAMETERS = ["log_rt_max", "log_phi", "logit_theta", "tc", "log_k", "delay_mean", "delay_sd"]


def summarise_chain(chain: np.ndarray, names: list[str]):
    """Posterior summary with R-hat and effective sample size, for a (steps, walkers, dim) chain.

    The keyword that sets the interval width has been spelled two ways across ArviZ releases, so
    both are tried and the columns are renamed to one set of names for everything downstream.
    """
    idata = az.from_dict({"posterior": {n: chain[:, :, i].T for i, n in enumerate(names)}})
    try:
        summary = az.summary(idata, ci_prob=0.94, ci_kind="hdi", round_to=4)
    except TypeError:
        summary = az.summary(idata, hdi_prob=0.94, round_to=4)
    return summary.rename(columns={"hdi94_lb": "hdi_lb", "hdi94_ub": "hdi_ub", "hdi_3%": "hdi_lb", "hdi_97%": "hdi_ub"})


@dataclass(frozen=True)
class Priors:
    """Priors on the free parameters, as (location, scale) on the scale each is sampled on.

    The defaults are weakly informative rather than vague. Transmission potential is centred on 3,
    the middle of the range reported for dengue, with a standard deviation of 1 on the log scale,
    which spans roughly 0.4 to 22. The dispersion and the vector scale are loose enough that the
    data decide them.

    ``tc_bounds`` is the one to set per study: the first and last day of the season on which
    reactive vector control could plausibly have begun. Left as None it becomes the middle 60 per
    cent of the season, which is a guess and should be replaced by what you know about the
    response.
    """

    log_rt_max: tuple[float, float] = (np.log(3), 1.0)
    log_phi: tuple[float, float] = (np.log(10), 1.5)
    logit_theta: tuple[float, float] = (0.0, 1.5)
    log_k: tuple[float, float] = (np.log(20), 1.5)
    tc_bounds: tuple[float, float] | None = None
    rt_max_bounds: tuple[float, float] = (1.0, 30.0)
    delay_mean_bounds: tuple[float, float] = (3.0, 40.0)
    delay_sd_bounds: tuple[float, float] = (1.0, 30.0)


@dataclass
class DelayPrior:
    mean: float
    sd: float
    mean_se: float
    sd_se: float

    @classmethod
    def from_nowcast(cls, nowcast: dict) -> DelayPrior:
        """Gaussian prior from the bootstrap 95% intervals of the nowcast (width / 3.92)."""
        return cls(
            mean=nowcast["delay_mean_days"],
            sd=nowcast["delay_sd_days"],
            mean_se=float(np.diff(nowcast["delay_mean_ci95"])[0]) / 3.92,
            sd_se=float(np.diff(nowcast["delay_sd_ci95"])[0]) / 3.92,
        )


@dataclass
class Calibration:
    """The likelihood, the prior and the sampler for one season of reports.

    ``season`` is the forcing the model runs on and ``reports`` the series it is fitted to, as
    (label, time in days since the season start, new cases in that report). `Study.calibration`
    builds both from a study file, which is how this is normally reached.

    ``n_obs`` truncates the reports to the first n, which is how a fit is replayed as it would have
    looked earlier in the season.
    """

    delay: DelayPrior
    season: tm.Season
    reports: tuple[np.ndarray, np.ndarray, np.ndarray]
    s0: float = 1.0
    control: bool = True
    n_obs: int | None = None
    priors: Priors = field(default_factory=Priors)

    def __post_init__(self):
        self.weeks, te, obs = self.reports
        n = len(obs) if self.n_obs is None else self.n_obs
        self.report_times, self.observed = np.asarray(te)[:n], np.asarray(obs)[:n]
        if self.priors.tc_bounds is None:
            # Nothing here knows when a response began, so the fallback is the middle 60 per cent
            # of the season: wide enough to contain most real responses, narrow enough to keep the
            # control midpoint out of the tails where it is unidentifiable.
            span = self.season.n_days
            self.priors = replace(self.priors, tc_bounds=(0.2 * span, 0.8 * span))

    def unpack(self, p: np.ndarray) -> tuple[float, ...]:
        log_r, log_phi, logit_th, tc, log_k, d_mu, d_sd = p
        theta = float(special.expit(logit_th)) if self.control else 0.0
        return float(np.exp(log_r)), float(np.exp(log_phi)), theta, float(tc), float(np.exp(log_k)), d_mu, d_sd

    def log_prior(self, p: np.ndarray) -> float:
        log_r, log_phi, logit_th, tc, log_k, d_mu, d_sd = p
        pr = self.priors
        inside = (
            pr.tc_bounds[0] <= tc <= pr.tc_bounds[1]
            and np.log(pr.rt_max_bounds[0]) < log_r < np.log(pr.rt_max_bounds[1])
            and pr.delay_mean_bounds[0] < d_mu < pr.delay_mean_bounds[1]
            and pr.delay_sd_bounds[0] < d_sd < pr.delay_sd_bounds[1]
        )
        if not inside:
            return -np.inf
        dp = self.delay
        return float(
            stats.norm.logpdf(log_r, *pr.log_rt_max)
            + stats.norm.logpdf(log_phi, *pr.log_phi)
            + stats.norm.logpdf(log_k, *pr.log_k)
            + stats.norm.logpdf(logit_th, *pr.logit_theta)
            + stats.norm.logpdf(d_mu, dp.mean, dp.mean_se)
            + stats.norm.logpdf(d_sd, dp.sd, dp.sd_se)
        )

    def expected_reports(self, p: np.ndarray, report_times: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        rt, phi, theta, tc, _, d_mu, d_sd = self.unpack(p)
        sim = self.season.simulate(rt, phi, theta, tc, s0=self.s0)
        te = self.report_times if report_times is None else report_times
        cumulative = tm.delay_kernel(d_mu, d_sd, te, self.season.n_days) @ sim["reported_onsets"]
        return np.diff(np.r_[0, cumulative]), sim

    def pointwise_loglik(self, p: np.ndarray) -> np.ndarray:
        k = self.unpack(p)[4]
        mu = np.clip(self.expected_reports(p)[0], 1e-8, None)
        y = self.observed
        return (
            special.gammaln(y + k)
            - special.gammaln(k)
            - special.gammaln(y + 1)
            + k * np.log(k / (k + mu))
            + y * np.log(mu / (k + mu))
        )

    def log_posterior(self, p: np.ndarray) -> float:
        lp = self.log_prior(p)
        if not np.isfinite(lp):
            return -np.inf
        ll = float(self.pointwise_loglik(p).sum())
        return lp + ll if np.isfinite(ll) else -np.inf

    def _tc_start_window(self) -> tuple[float, float]:
        """Where the control midpoint may start: the prior's window, held off its own edges.

        A sampler started exactly on a bound cannot move outwards and barely moves inwards, so
        the usable window is the prior minus a margin at each end.
        """
        lo, hi = self.priors.tc_bounds
        margin = max(0.02 * (hi - lo), 1.0)
        return lo + margin, hi - margin

    def find_map(self, n_starts: int = 12, seed: int = 1) -> np.ndarray:
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(n_starts):
            x0 = np.array(
                [
                    np.log(rng.uniform(1.5, 6)),
                    np.log(rng.uniform(2, 40)),
                    rng.normal(0, 1),
                    rng.uniform(*self._tc_start_window()),
                    np.log(20),
                    self.delay.mean,
                    self.delay.sd,
                ]
            )
            r = optimize.minimize(
                lambda x: -self.log_posterior(x),
                x0,
                method="Nelder-Mead",
                options=dict(maxiter=4000, xatol=1e-4, fatol=1e-4),
            )
            if np.isfinite(r.fun) and (best is None or r.fun < best.fun):
                best = r
        return best.x

    def sample(
        self,
        n_walkers: int = 32,
        n_steps: int = 10000,
        burn: float = 0.35,
        thin: int = 10,
        seed: int = 17,
        start: np.ndarray | None = None,
    ) -> Posterior:
        rng = np.random.default_rng(seed)
        start = self.find_map(seed=seed) if start is None else start
        lo, hi = self._tc_start_window()
        start = np.array(start, float)
        start[3] = np.clip(start[3], lo, hi)
        p0 = start + 1e-3 * rng.standard_normal((n_walkers, len(start)))
        # The control midpoint is the one coordinate with a hard prior, and walkers pushed outside
        # it would all be pulled back to the same number. A column of identical values makes the
        # starting cloud singular and emcee refuses it, so the window is kept a little wider than
        # the jitter that fills it.
        p0[:, 3] = np.clip(p0[:, 3], lo, hi)
        sampler = emcee.EnsembleSampler(n_walkers, len(start), self.log_posterior)
        # emcee draws its proposals from numpy's global random state unless it is told otherwise,
        # and a global state is seeded from the operating system, so two identical runs would
        # return different chains. Seeding the sampler itself makes a fit reproducible: same study,
        # same seed, same posterior, which is what lets one person check another's numbers.
        sampler.random_state = np.random.RandomState(seed).get_state()
        sampler.run_mcmc(p0, n_steps, progress=False)
        discard = int(burn * n_steps)
        return Posterior(self, sampler, start, discard, thin)


@dataclass
class Posterior:
    model: Calibration
    sampler: emcee.EnsembleSampler
    map_estimate: np.ndarray
    discard: int
    thin: int

    @property
    def draws(self) -> np.ndarray:
        return self.sampler.get_chain(discard=self.discard, thin=self.thin, flat=True)

    def diagnostics(self) -> dict:
        chain = self.sampler.get_chain(discard=self.discard)  # (steps, walkers, dim)
        summary = summarise_chain(chain, PARAMETERS)
        ll = np.array([self.model.pointwise_loglik(p) for p in self.draws[::2]])
        lppd = float(np.sum(np.log(np.mean(np.exp(ll), 0))))
        p_waic = float(np.sum(np.var(ll, 0)))
        # PSIS-LOO on the pointwise log-likelihood; the posterior group is a placeholder ArviZ requires.
        # The pointwise terms are kept because comparing two prior-immunity scenarios means comparing
        # their elpd, and the standard error of that difference comes from the per-observation
        # differences. Without them the comparison can only be stated, not quantified.
        loo = az.loo(
            az.from_dict({"posterior": {"x": np.zeros((1, ll.shape[0]))}, "log_likelihood": {"y": ll[None]}}),
            pointwise=True,
        )
        return dict(
            summary=summary.to_dict(orient="index"),
            acceptance=float(np.mean(self.sampler.acceptance_fraction)),
            waic=-2 * (lppd - p_waic),
            p_waic=p_waic,
            elpd_loo=float(loo.elpd),
            se_elpd_loo=float(loo.se),
            p_loo=float(loo.p),
            pareto_k_max=float(np.max(np.asarray(loo.pareto_k))),
            pareto_k=np.asarray(loo.pareto_k).round(3).tolist(),
            pointwise_loo_elpd=np.asarray(loo.elpd_i).round(3).tolist(),
            n_loo_draws=int(ll.shape[0]),
            rhat_max=float(summary.r_hat.max()),
            ess_bulk_min=float(summary.ess_bulk.min()),
        )
