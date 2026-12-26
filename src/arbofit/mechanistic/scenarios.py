"""Posterior summaries, counterfactual interventions and vaccination for the 2026 season.

Every quantity is computed over posterior draws, so the intervals carry parameter uncertainty. Two
conventions matter for interpretation:

* Infections are reported onsets divided by the reporting ratio rho. The ratio is not identifiable from
  case data; we take rho ~ Beta(4, 36) (mean 0.10: about a quarter of infections are symptomatic and
  about 40% of those are reported), which in the near-linear regime of a 0.4% attack rate simply
  rescales infections and the force of infection.
* Case-triggered responses. In counterfactuals that change transmission (prevention, Wolbachia,
  importation, climate), the reactive control is assumed to start when cumulative reports reach the
  level at which it started in the observed season, not on the same calendar date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import calibration as cal
from . import transmission as tm


def report_grid(n_days: int) -> np.ndarray:
    """Half-day grid over a season, used wherever a cumulative report curve has to be inverted."""
    return np.arange(0, n_days, 0.5)


def _q(x, p=(2.5, 50, 97.5), nd=3):
    return [round(float(v), nd) for v in np.percentile(x, p)]


def posterior_summary(
    model: cal.Calibration,
    draws: np.ndarray,
    rng: np.random.Generator,
    season_start: pd.Timestamp,
    forecast_weeks: int = 8,
    rt_on: dict[str, str] | None = None,
) -> dict:
    """Transmission potential, control, force of infection, burden and the remaining-season forecast.

    ``season_start`` is the calendar date of day zero, which is what turns model days into dates.
    ``rt_on`` names the dates at which to report R_T, written as ``{"1 Aug": "2027-08-01"}``; with
    none given, the first day of each month of the season is used. The length of the season comes
    from the model's own forcing.
    """
    start = pd.Timestamp(season_start)
    n_days = model.season.n_days
    dates = start + pd.to_timedelta(np.arange(n_days), "D")
    if rt_on is None:
        months = pd.date_range(start, start + pd.Timedelta(days=n_days - 1), freq="MS")
        rt_on = {d.strftime("%-d %b"): str(d.date()) for d in months}
    rho = rng.beta(4, 36, len(draws))
    infections, foi_peak, foi_day, below_one, rt_paths, reported_paths = [], [], [], [], [], []
    for p, r in zip(draws, rho, strict=True):
        rt, phi, theta, tc, *_ = model.unpack(p)
        sim = model.season.simulate(rt, phi, theta, tc, s0=model.s0)
        scale = 0.1 / r
        infections.append(sim["infection_onsets"].sum() * scale)
        foi_peak.append(sim["foi"].max() * scale)
        foi_day.append(int(sim["foi"].argmax()))
        later = np.flatnonzero((sim["rt"] < 1) & (np.arange(n_days) > 60))
        below_one.append(later[0] if len(later) else np.nan)
        rt_paths.append(sim["rt"])
        reported_paths.append(sim["reported_onsets"])
    infections = np.array(infections)
    rt_paths = np.array(rt_paths)
    theta_s = np.array([model.unpack(p)[2] for p in draws])
    tc_s = np.array([model.unpack(p)[3] for p in draws])
    b1 = np.array(below_one)
    b1 = b1[np.isfinite(b1)]

    def day(x):
        return str((start + pd.Timedelta(days=int(x))).date())

    out = {
        "rt_max": _q(np.exp(draws[:, 0]), nd=2),
        "rt_on": {
            lab: _q(rt_paths[:, (pd.Timestamp(d) - start).days], nd=2)
            for lab, d in rt_on.items()
            if 0 <= (pd.Timestamp(d) - start).days < n_days
        },
        "rt_below_one": {
            "median": day(np.median(b1)),
            "ci95": [day(np.percentile(b1, 2.5)), day(np.percentile(b1, 97.5))],
        },
        "control_theta": _q(theta_s),
        "control_midpoint": {
            "median": day(np.median(tc_s)),
            "ci95": [day(np.percentile(tc_s, 2.5)), day(np.percentile(tc_s, 97.5))],
        },
        "infections": _q(infections, nd=0),
        "attack_rate_pct": _q(100 * infections / model.season.population),
        "foi_peak_per_100k_day": _q(1e5 * np.array(foi_peak), nd=2),
        "foi_peak_date": day(np.median(foi_day)),
    }
    # forecast of reports for the weeks after the last observed report
    last_end = model.report_times[-1]
    te_future = last_end + 7 * np.arange(1, forecast_weeks + 1)
    sims = []
    for p, rep in zip(draws, reported_paths, strict=True):
        k, d_mu, d_sd = model.unpack(p)[4:]
        inc = np.diff(tm.delay_kernel(d_mu, d_sd, np.r_[last_end, te_future], model.season.n_days) @ rep)
        sims.append(rng.negative_binomial(k, k / (k + np.clip(inc, 1e-8, None))))
    sims = np.array(sims)
    out["forecast"] = {
        # Labelled by the report it continues from rather than by a week number, because a study
        # elsewhere may label its reports by date, by epidemiological week or by anything else.
        "after_report": str(model.weeks[-1]) if len(model.weeks) else "",
        "reports_ahead": int(forecast_weeks),
        "weekly_median": np.median(sims, 0).round().tolist(),
        "total": _q(sims.sum(1), nd=0),
    }
    out["dates"] = [str(d.date()) for d in dates]
    out["_paths"] = {"rt": rt_paths, "reported": np.array(reported_paths)}
    return out


def _triggered_midpoint(model, p, sim_kwargs, season=None, phi_mult=1.0):
    """Day on which cumulative reports under a counterfactual reach the observed trigger level."""
    rt, phi, theta, tc, k, d_mu, d_sd = model.unpack(p)
    grid = report_grid(model.season.n_days)
    W = tm.delay_kernel(d_mu, d_sd, grid, model.season.n_days)
    observed = model.season.simulate(rt, phi, 0.0, tc, s0=model.s0)["reported_onsets"]
    level = np.interp(tc, grid, W @ observed)
    season = season or model.season
    alt = season.simulate(rt, phi * phi_mult, 0.0, tc, s0=model.s0, **sim_kwargs)["reported_onsets"]
    hit = np.flatnonzero(W @ alt >= level)
    return grid[hit[0]] if len(hit) else 1e4


def interventions(
    model: cal.Calibration,
    draws: np.ndarray,
    season_start: pd.Timestamp,
    base_temperature: np.ndarray | None = None,
    prevention_from: str | None = None,
    climate_deltas: dict[str, np.ndarray] | None = None,
) -> list[dict]:
    """Reported cases over the season under alternative control, prevention, importation and climate.

    Every row answers the same question in a different world: how many cases would have been
    reported if one thing had been different. The observed row is the model as fitted, so the
    percentage change in every other row is read against it.

    ``season_start`` dates day zero. ``base_temperature`` is the series the warming arms are added
    to, on the integration grid, and defaults to the forcing the model was fitted with.
    ``prevention_from`` is the date pre-season source reduction begins, a month after the season
    opens if not given. ``climate_deltas`` adds one arm per entry, each a monthly temperature
    departure for the twelve months of the year, which is how a downscaled projection enters:
    ``{"CMIP6 2041-2050": array_of_12}``.
    """
    s = model.season
    start = pd.Timestamp(season_start)

    def total(p, tc=None, theta=None, season=None, phi_mult=1.0, **kw):
        rt, phi, th, tcc, *_ = model.unpack(p)
        season = season or s
        return season.simulate(
            rt, phi * phi_mult, th if theta is None else theta, tcc if tc is None else tc, s0=model.s0, **kw
        )["reported_onsets"].sum()

    def triggered(p, season=None, phi_mult=1.0, **kw):
        tc = _triggered_midpoint(model, p, kw, season, phi_mult)
        return total(p, tc=tc, season=season, phi_mult=phi_mult, **kw)

    base = np.array([total(p) for p in draws])

    def row(label, values):
        change = 100 * (values / base - 1)
        return dict(scenario=label, reported=_q(values, nd=0), change_pct=_q(change, nd=1))

    prevention_day = 31.0 if prevention_from is None else (pd.Timestamp(prevention_from) - start).days
    june1 = (s.t >= prevention_day).astype(float)
    T_base = s.T if base_temperature is None else np.asarray(base_temperature, float)
    t_mid = np.arange(len(T_base)) * s.dt

    def like(temp):
        return tm.Season(temperature=temp, imports=s.imports, population=s.population, dt=s.dt, m_floor=s.m_floor)

    warm1, warm2 = like(T_base + 1.0), like(T_base + 2.0)
    climate_arms = [("+1 C", warm1), ("+2 C", warm2)]
    for label, monthly in (climate_deltas or {}).items():
        # A downscaled projection arrives as twelve monthly departures. They are placed at the
        # middle of their month and interpolated onto the integration grid, so a season that starts
        # in May uses the May-to-December part of the year and ignores the rest.
        monthly = np.asarray(monthly, float)
        if monthly.size != 12:
            raise ValueError(f"climate arm '{label}' needs 12 monthly deltas, got {monthly.size}")
        mid_month = np.array([(pd.Timestamp(start.year, mo, 15) - start).days for mo in range(1, 13)], float)
        climate_arms.append((label, like(T_base + np.interp(t_mid, mid_month, monthly))))

    rows = [
        row("Observed (estimated control)", base),
        row("No vector control", np.array([total(p, theta=0.0) for p in draws])),
    ]
    for d in (7, 14, 21):
        rows.append(row(f"Control {d} days earlier", np.array([total(p, tc=model.unpack(p)[3] - d) for p in draws])))
    rows.append(row("Control 14 days later", np.array([total(p, tc=model.unpack(p)[3] + 14) for p in draws])))
    rows.append(
        row("Control twice as intense", np.array([total(p, theta=1 - (1 - model.unpack(p)[2]) / 2) for p in draws]))
    )
    for r in (0.2, 0.4):
        rows.append(
            row(
                f"Source reduction {int(100 * r)}% from 1 June",
                np.array([triggered(p, m_mult=1 - r * june1) for p in draws]),
            )
        )
    for r in (0.4, 0.6):
        rows.append(
            row(f"Wolbachia, R_T -{int(100 * r)}%", np.array([triggered(p, bscale=np.sqrt(1 - r)) for p in draws]))
        )
    for mult in (0.5, 2.0):
        rows.append(row(f"Importation x{mult:g}", np.array([triggered(p, phi_mult=mult) for p in draws])))
    for lab, season in climate_arms:
        rows.append(row(f"Climate {lab}", np.array([triggered(p, season=season) for p in draws])))
    return rows


def vaccination(model: cal.Calibration, draws: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """Pre-season vaccination (leaky efficacy) and a reactive campaign during the outbreak.

    Efficacies: TAK-003 53.5% against virologically confirmed dengue in seronegatives, the relevant
    group in an almost fully susceptible population (Rivera et al. 2022); Butantan-DV 69.6% against
    DENV-2 (Kallas et al. 2024). Neither vaccine is licensed for US residents in 2026.
    """
    rho = rng.beta(4, 36, len(draws))
    n = model.season.population

    def totals(p, **kw):
        rt, phi, th, tc, *_ = model.unpack(p)
        tc = _triggered_midpoint(model, p, kw) if kw else tc
        return model.season.simulate(rt, phi, th, tc, s0=model.s0, **kw)["reported_onsets"].sum()

    base = np.array([totals(p) for p in draws])
    out = []
    for name, ve in [("TAK-003", 0.535), ("Butantan-DV", 0.696)]:
        for cov in (0.1, 0.3, 0.5):
            x = np.array([totals(p, susceptibility_reduction=cov * ve) for p in draws])
            averted = np.clip(base - x, 1e-9, None)
            out.append(
                dict(
                    vaccine=name,
                    timing="pre-season",
                    coverage=cov,
                    reduction_pct=_q(100 * (1 - x / base), nd=1),
                    doses_per_reported_case_averted=_q(cov * n / averted, nd=0),
                    doses_per_infection_averted=_q(cov * n / (averted / rho), nd=0),
                )
            )
        # reactive: 10,000 doses per day from the control midpoint, protection after 28 days, cap 30%
        x = []
        for p in draws:
            rt, phi, th, tc, *_ = model.unpack(p)
            cover = np.clip((model.season.t - tc - 28) * 1e4 / n, 0, 0.30)
            x.append(
                model.season.simulate(rt, phi, th, tc, s0=model.s0, susceptibility_reduction=cover * ve)[
                    "reported_onsets"
                ].sum()
            )
        x = np.array(x)
        out.append(
            dict(
                vaccine=name,
                timing="reactive (10,000 doses/day from control start)",
                coverage=0.30,
                reduction_pct=_q(100 * (1 - x / base), nd=1),
                doses_per_reported_case_averted=_q(0.30 * n / np.clip(base - x, 1e-9, None), nd=0),
            )
        )
    return out


def elasticities(T: float = 27.5) -> dict:
    """d log R_T / d log p at temperature T (R_T is the square of R0, so these are twice the NGM indices)."""
    a, b, c, pdr, mu, _ = tm.vector_traits(T)

    def rt(a_=a, mu_=mu, pdr_=pdr, m=1.0):
        return a_**2 * b * c * m * tm.eip_survival(pdr_, mu_) / (tm.GAMMA * mu_)

    eps = 1e-4

    def el(**kw):
        name, base = next(iter(kw.items()))
        return float((np.log(rt(**{name: base * (1 + eps)})) - np.log(rt())) / np.log(1 + eps))

    return {"vector_density": 1.0, "biting_rate": el(a_=a), "adult_mortality": el(mu_=mu), "eip_rate": el(pdr_=pdr)}


def phase_diagram(model: cal.Calibration, p: np.ndarray, x_values, y_values, kind: str) -> np.ndarray:
    """Season total of reported cases on a two-parameter grid (Islam et al. 2024, Fig. 6 analogue).

    kind = "transmission_control": x = multiplier on R_T,max, y = shift of the control midpoint (days)
    kind = "climate_imports":      x = uniform warming (C),   y = multiplier on importation
    """
    rt, phi, theta, tc, *_ = model.unpack(p)
    T_base = model.season.T
    Z = np.zeros((len(y_values), len(x_values)))
    for j, x in enumerate(x_values):
        season = tm.Season(temperature=T_base + x) if kind == "climate_imports" else model.season
        for i, y in enumerate(y_values):
            if kind == "transmission_control":
                sim = season.simulate(rt * x, phi, theta, tc + y, s0=model.s0)
            else:
                sim = season.simulate(rt, phi * y, theta, tc, s0=model.s0)
            Z[i, j] = sim["reported_onsets"].sum()
    return Z


# Prior-immunity scenarios. The comparison between them has to be paired, because the four fits
# share the same 15 observations: the standard error of each elpd is about 4.6, but the standard
# error of the difference between two of them is under 0.5, and quoting the former would hide a
# comparison the data can actually make. The subsample is fixed at 4000 draws with a separate seed
# per scenario, because sharing one generator across a loop makes each model's draws depend on how
# long the previous model's chain happened to be.
S0_COMPARISON_DRAWS = 4000
S0_COMPARISON_SEEDS = {1.00: 5101, 0.90: 5102, 0.55: 5103, 0.40: 5104}


def s0_comparison(
    delay: cal.DelayPrior,
    chains: dict[float, np.ndarray],
    reference: float = 1.0,
    n_draws: int = S0_COMPARISON_DRAWS,
) -> dict:
    """PSIS-LOO for each prior-immunity scenario, with paired differences against the reference."""
    import arviz as az

    pointwise, out = {}, {}
    for s0, chain in chains.items():
        model = cal.Calibration(delay=delay, s0=s0)
        rng = np.random.default_rng(S0_COMPARISON_SEEDS.get(s0, 5100))
        draws = chain[rng.choice(len(chain), min(n_draws, len(chain)), replace=False)]
        ll = np.array([model.pointwise_loglik(p) for p in draws])
        loo = az.loo(
            az.from_dict({"posterior": {"x": np.zeros((1, ll.shape[0]))}, "log_likelihood": {"y": ll[None]}}),
            pointwise=True,
        )
        k = np.asarray(loo.pareto_k)
        pointwise[s0] = np.asarray(loo.elpd_i)
        # Only the predictive quantities go here. R_T,max for each scenario is reported once, in
        # "s0_scenarios", as exp(posterior mean of log R_T,max); repeating it here as the mean of
        # exp would put two different summaries of the same parameter in one file.
        out[f"{s0:.2f}"] = {
            "s0": s0,
            "n_draws": int(len(draws)),
            "elpd_loo": round(float(loo.elpd), 3),
            "se_elpd_loo": round(float(loo.se), 3),
            "p_loo": round(float(loo.p), 3),
            "pareto_k_max": round(float(k.max()), 3),
            "n_pareto_k_above_0_7": int((k > 0.7).sum()),
            "pointwise_loo_elpd": pointwise[s0].round(3).tolist(),
        }
    for s0 in chains:
        if s0 == reference:
            continue
        d = pointwise[s0] - pointwise[reference]
        delta = float(d.sum())
        se = float(d.std(ddof=1) * np.sqrt(len(d)))
        row = out[f"{s0:.2f}"]
        row["delta_elpd_vs_reference"] = round(delta, 3)
        row["se_delta_elpd_paired"] = round(se, 3)
        row["z_paired"] = round(delta / se, 2) if se else None
    out["reference_s0"] = reference
    return out


# Display names for the counterfactual keys. The keys above are written into results/scenarios.json
# and are identifiers: they stay as they are. What a reader sees in a figure is set here, so both
# figure scripts show the same wording and a rewording costs nothing downstream.
SCENARIO_LABEL = {
    "No vector control": "No vector control",
    "Control 14 days later": "Control 14 days later",
    "Control 14 days earlier": "Control 14 days earlier",
    "Control 7 days earlier": "Control 7 days earlier",
    "Control 21 days earlier": "Control 21 days earlier",
    "Control twice as intense": "Control twice as intense",
    "Source reduction 20% from 1 June": "Source reduction 20% from 1 June",
    "Source reduction 40% from 1 June": "Source reduction 40% from 1 June",
    "Wolbachia, R_T -40%": "$\\it{Wolbachia}$, $R_T$ \u221240%",
    "Wolbachia, R_T -60%": "$\\it{Wolbachia}$, $R_T$ \u221260%",
    "Importation x0.5": "Imports \u00d7 0.5",
    "Importation x2": "Imports \u00d7 2",
    "Climate +1 C": "Climate +1 \u00b0C",
    "Climate +2 C": "Climate +2 \u00b0C",
    "Climate CMIP6 2041-2050": "Climate, CMIP6 2041\u20132050",
}


def scenario_label(name: str) -> str:
    """Reader-facing name for a counterfactual key."""
    return SCENARIO_LABEL.get(name, name)
