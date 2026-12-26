"""Command-line entry point: one study file in, a fitted model and its consequences out.

Everything the tool does is driven by a YAML study file that says where the data are, how long the
season is and how many people live there. Nothing else is configured, and nothing about any
particular place is written into the code.

    arbofit init        my_study.yaml     write a commented template to fill in
    arbofit validate    my_study.yaml     check the file and the data it points at
    arbofit fit         my_study.yaml     sample the posterior, save the chain
    arbofit summarise   my_study.yaml     R_T(t), infections, attack rate, forecast
    arbofit scenarios   my_study.yaml     counterfactual control, prevention and climate
    arbofit multiseason my_study.yaml     fit several seasons at once: was this one unusual?
    arbofit project     my_study.yaml     stochastic projections of the seasons ahead
    arbofit figures     my_study.yaml     three panels: fit, R_T(t), counterfactuals
    arbofit backtest    my_study.yaml     score forecasters against each other, honestly
    arbofit dashboard   my_study.yaml     the data file the interactive dashboard reads
    arbofit run         my_study.yaml     validate, fit, summarise, scenarios, figures

Each command is idempotent and writes into ``output_dir``. ``fit`` is the expensive one and the
others read the chain it leaves behind, so a summary can be redone in seconds. Every run also
records the package version, the configuration as it was read, the seeds and the checksum of each
input file, so that a number can be traced back to what produced it.

Exit codes: 0 is success, 1 is a problem with the study or the data, and 2 means the sampler ran
but did not converge, which is worth a separate code because a pipeline should stop there rather
than carry on with estimates nobody should quote.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .study import Study, StudyError

TEMPLATE = """\
# An arbovirus transmission study. Every path is relative to this file.
#
# Fill in the blocks below and run
#     arbofit validate this_file.yaml
# which checks the data before anything expensive starts.

name: my_study
location: Somewhere County, Somewhere
population: 850000

# The window the model integrates over. Start it a month or two before the first local case, so the
# epidemic has somewhere to grow from, and end it after transmission has clearly stopped.
season:
  start: 2027-05-01
  end: 2027-12-31

data:
  # Locally acquired cases by the date each report covers. Set cumulative: true for a running total.
  reports:
    path: data/local_cases.csv
    date: week_end
    value: new_cases
    cumulative: false

  # Mean air temperature in degrees Celsius, daily or coarser. Interpolated onto the model grid.
  temperature:
    path: data/temperature.csv
    date: date
    value: tmean

  # Travel-associated cases. Strongly recommended: without them the epidemic has no source.
  imports:
    path: data/travel_cases.csv
    date: week_end
    value: new_cases

  # Optional, and what the 'multiseason' and 'project' commands need.
  #
  # history: one row per year, how many locally acquired and imported cases that year recorded.
  # Years with no local cases are the informative ones: they are what says that importation alone
  # does not produce an outbreak.
  #
  # monthly_temperature: mean temperature by month over as long a record as you have. Thirty years
  # is the usual choice. The projections take their seasonal shape from it.
  #
  # history:
  #   path: data/annual_cases.csv
  #   year: year
  #   local: local_cases
  #   imported: imported_cases
  # monthly_temperature:
  #   path: data/temperature_monthly.csv
  #   date: month
  #   value: tmean

# Onset-to-report delay in days. From a line list: the mean and standard deviation of
# (report date - onset date), with the standard errors of those two estimates.
delay:
  mean: 19.0
  sd: 12.0
  mean_se: 1.0
  sd_se: 1.0

# Fraction of the population susceptible when the season starts. Leave at 1.0 unless a serological
# survey says otherwise; it is not identifiable from case counts alone.
s0: 1.0

# Fraction of infections that end up as reported cases. It rescales the burden and nothing else.
reporting_ratio: 0.1

mcmc:
  walkers: 64
  steps: 30000
  burn_fraction: 0.4
  thin: 10
  seed: 1

# Priors, on the scale each parameter is sampled on. The defaults are weakly informative and suit
# most settings; tc_bounds is the one to think about, since it is the window in which reactive vector
# control could plausibly have started, in days since the start of the season.
# priors:
#   log_rt_max: [1.0986, 1.0]
#   tc_bounds: [92, 170]

output_dir: results
"""


# ------------------------------------------------------------------------------------- provenance
def _checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def _provenance(study: Study, command: str, extra: dict | None = None) -> dict:
    inputs = {}
    for name, spec in (("reports", study.reports), ("temperature", study.temperature), ("imports", study.imports)):
        if spec is not None and spec.path.exists():
            inputs[name] = {"path": str(spec.path), "sha256_16": _checksum(spec.path)}
    return {
        "command": command,
        "arbofit_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "study_file": str(study.source) if study.source else None,
        "study": {
            "name": study.name,
            "location": study.location,
            "population": study.population,
            "season": [str(study.season_start.date()), str(study.season_end.date())],
            "s0": study.s0,
            "reporting_ratio": study.reporting_ratio,
            "mcmc": asdict(study.mcmc),
            "control": asdict(study.control),
        },
        "inputs": inputs,
        **(extra or {}),
    }


def _write(study: Study, name: str, payload: dict) -> Path:
    study.output_dir.mkdir(parents=True, exist_ok=True)
    path = study.output_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def _load(study: Study, name: str) -> dict:
    path = study.output_dir / f"{name}.json"
    if not path.exists():
        raise StudyError(f"{path} is missing; run the earlier step first")
    return json.loads(path.read_text())


def _chain_path(study: Study) -> Path:
    return study.output_dir / f"chain_{study.name}.npy"


# ---------------------------------------------------------------------------------------- commands
def cmd_init(args) -> int:
    path = Path(args.config)
    if path.exists() and not args.force:
        print(f"{path} already exists; pass --force to overwrite")
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE)
    print(f"wrote {path}\nedit it, then run: arbofit validate {path}")
    return 0


def cmd_validate(args) -> int:
    study = Study.from_yaml(args.config)
    print(study.describe())
    problems = study.validate()
    if not problems:
        print("\nno problems found")
        return 0
    print(f"\n{len(problems)} problem(s):")
    for p in problems:
        print(f"  - {p}")
    return 1


def cmd_fit(args) -> int:
    study = Study.from_yaml(args.config)
    problems = study.validate()
    blocking = [p for p in problems if "no imported cases" not in p]
    if blocking and not args.force:
        print("the study does not validate; fix these or pass --force:")
        for p in blocking:
            print(f"  - {p}")
        return 1

    model = study.calibration()
    m = study.mcmc
    if args.steps:
        m.steps = args.steps
    if args.walkers:
        m.walkers = args.walkers
    print(f"{len(model.observed)} reports, {model.season.n_days} days, {m.walkers} walkers x {m.steps} steps")
    t0 = time.time()
    posterior = model.sample(n_walkers=m.walkers, n_steps=m.steps, burn=m.burn_fraction, thin=m.thin, seed=m.seed)
    draws = posterior.draws
    study.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(_chain_path(study), draws)
    diag = posterior.diagnostics()
    elapsed = time.time() - t0

    # The two numbers that decide whether the fit can be used at all. R-hat above 1.01 or a bulk
    # effective sample size under 400 means the chain has not converged, whatever the estimates say.
    converged = diag["rhat_max"] <= 1.01 and diag["ess_bulk_min"] >= 400
    diag["converged"] = bool(converged)
    diag["n_draws"] = int(len(draws))
    diag["seconds"] = round(elapsed, 1)
    _write(study, "calibration", {**diag, "provenance": _provenance(study, "fit")})

    rt = float(np.exp(np.median(draws[:, 0])))
    lo, hi = (float(np.exp(v)) for v in np.percentile(draws[:, 0], [2.5, 97.5]))
    print(f"R_T,max {rt:.2f} [{lo:.2f}, {hi:.2f}]   elpd {diag['elpd_loo']:.2f} +/- {diag['se_elpd_loo']:.2f}")
    print(f"R-hat {diag['rhat_max']:.4f}   bulk ESS {diag['ess_bulk_min']:.0f}   {elapsed / 60:.1f} min")
    if not converged:
        print("NOT CONVERGED: raise mcmc.steps and run again before using these numbers")
        return 2
    if diag["pareto_k_max"] > 0.7:
        print(f"Pareto k reaches {diag['pareto_k_max']:.2f}: the elpd is unreliable for some observations")
    return 0


def cmd_summarise(args) -> int:
    from .mechanistic import scenarios

    study = Study.from_yaml(args.config)
    model = study.calibration()
    chain = np.load(_chain_path(study))
    rng = np.random.default_rng(study.mcmc.seed)
    draws = chain[rng.choice(len(chain), size=min(args.draws, len(chain)), replace=False)]
    out = scenarios.posterior_summary(model, draws, rng, season_start=study.season_start)
    out.pop("_paths", None)
    out["provenance"] = _provenance(study, "summarise", {"draws": len(draws)})
    path = _write(study, "posterior_summary", out)
    print(f"R_T,max {out['rt_max']}")
    print(f"infections {out['infections']}   attack rate {out['attack_rate_pct']} %")
    print(f"R_T below 1 on {out['rt_below_one']['median']} {out['rt_below_one']['ci95']}")
    print(f"wrote {path}")
    return 0


def cmd_scenarios(args) -> int:
    from .mechanistic import scenarios

    study = Study.from_yaml(args.config)
    model = study.calibration()
    chain = np.load(_chain_path(study))
    rng = np.random.default_rng(study.mcmc.seed)
    draws = chain[rng.choice(len(chain), size=min(args.draws, len(chain)), replace=False)]
    rows = scenarios.interventions(
        model,
        draws,
        season_start=study.season_start,
        base_temperature=study.temperature_grid(),
        prevention_from=str((study.season_start + np.timedelta64(31, "D")).date()),
    )
    _write(study, "scenarios", {"interventions": rows, "provenance": _provenance(study, "scenarios")})
    width = max(len(r["scenario"]) for r in rows)
    for r in rows:
        q = r["change_pct"]
        print(f"  {r['scenario']:<{width}}  {q[1]:+7.1f}%  [{q[0]:+.1f}, {q[2]:+.1f}]")
    return 0


def cmd_figures(args) -> int:
    import matplotlib.pyplot as plt
    import pandas as pd

    from . import plotting as P

    study = Study.from_yaml(args.config)
    model = study.calibration()
    chain = np.load(_chain_path(study))
    summary = _load(study, "posterior_summary")
    rng = np.random.default_rng(study.mcmc.seed)
    draws = chain[rng.choice(len(chain), size=min(400, len(chain)), replace=False)]

    P.setup()
    fig, ax = plt.subplots(1, 3, figsize=(P.DOUBLE, 2.5))
    dates = study.season_start + pd.to_timedelta(np.arange(model.season.n_days), "D")

    expected = np.array([model.expected_reports(p)[0] for p in draws])
    report_dates = study.season_start + pd.to_timedelta(model.report_times, "D")
    a = ax[0]
    a.fill_between(report_dates, *np.percentile(expected, [2.5, 97.5], axis=0), color=P.BLUE, alpha=0.18, lw=0)
    a.plot(report_dates, np.median(expected, 0), color=P.BLUE, lw=1.2, label="expected")
    a.plot(report_dates, model.observed, "o", color=P.INK, ms=3, label="reported")
    a.set_ylabel("Cases per report")
    a.set_title(f"{study.location}: fit")
    a.legend()
    P.panel_label(a, "a")

    rt = np.array([model.season.simulate(*model.unpack(p)[:4], s0=model.s0)["rt"] for p in draws])
    b = ax[1]
    b.fill_between(dates, *np.percentile(rt, [2.5, 97.5], axis=0), color=P.GREEN, alpha=0.18, lw=0)
    b.plot(dates, np.median(rt, 0), color=P.GREEN, lw=1.2)
    b.axhline(1, color=P.INK2, lw=0.6, ls="--")
    b.set_ylabel(r"$R_T(t)$")
    b.set_title("Type reproduction number")
    P.panel_label(b, "b")

    c = ax[2]
    try:
        rows = _load(study, "scenarios")["interventions"][1:]
        med = [r["change_pct"][1] for r in rows]
        yy = np.arange(len(rows))
        c.barh(yy, med, color=[P.VERMILION if v > 0 else P.BLUE for v in med], height=0.6)
        c.set_yticks(yy, [r["scenario"] for r in rows])
        c.invert_yaxis()
        c.axvline(0, color=P.INK2, lw=0.6)
        c.set_xlabel("Change in reported cases (%)")
        c.grid(axis="y", visible=False)
    except StudyError:
        c.text(0.5, 0.5, "run 'scenarios' first", ha="center", transform=c.transAxes, color=P.GRAY)
        c.set_axis_off()
    c.set_title("Counterfactuals")
    P.panel_label(c, "c")

    for axis in ax[:2]:
        axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    P.save(fig, study.output_dir / study.name)
    print(f"wrote {study.output_dir / study.name}.png and .pdf")
    print(f"attack rate {summary['attack_rate_pct']} %")
    return 0


def cmd_multiseason(args) -> int:
    """Fit every season in the history table at once, then say how unusual the fitted one was."""
    study = Study.from_yaml(args.config)
    model = study.multiseason(hierarchical=not args.pooled)
    single = np.load(_chain_path(study)) if _chain_path(study).exists() else None
    if single is None:
        print("no chain found: run 'arbofit fit' first, so the walkers have somewhere to start")
        return 1
    start = np.median(single, axis=0)
    m = study.mcmc
    steps = args.steps or m.steps
    kind = "pooled" if args.pooled else "hierarchical"
    print(f"{len(model.years)} seasons, {kind}, {m.walkers} walkers x {steps} steps")
    t0 = time.time()
    res = model.sample(start, n_walkers=m.walkers, n_steps=steps, burn=m.burn_fraction, thin=m.thin, seed=m.seed)
    draws = res.pop("draws")
    np.save(study.output_dir / f"chain_{study.name}_{kind}.npy", draws)
    q = model.unpack(np.median(draws, axis=0))
    res["map_estimate"] = res["map_estimate"].tolist()
    res["season_effects"] = model.season_effects(draws)
    res["tau"] = round(float(q["tau"]), 4)
    res["rt_max_average_season"] = round(float(q["rt_max"]), 4)
    res["seconds"] = round(time.time() - t0, 1)
    res["converged"] = bool(res["rhat_max"] <= 1.01 and res["ess_bulk_min"] >= 400)
    res["provenance"] = _provenance(study, f"multiseason ({kind})")
    _write(study, f"multiseason_{kind}", res)

    print(f"elpd {res['elpd_loo']:.2f} +/- {res['se_elpd_loo']:.2f}   R-hat {res['rhat_max']:.4f}")
    if not args.pooled:
        fitted = res["season_effects"].get(str(study.season_start.year))
        print(f"between-season SD tau {res['tau']:.2f}")
        if fitted:
            span = f"[{fitted[0]:.1f}, {fitted[2]:.1f}]"
            print(f"{study.season_start.year} was {fitted[1]:.1f}x an average season {span}")
    if not res["converged"]:
        print("NOT CONVERGED: raise mcmc.steps and run again before using these numbers")
        return 2
    other = study.output_dir / ("multiseason_hierarchical.json" if args.pooled else "multiseason_pooled.json")
    if other.exists():
        o = json.loads(other.read_text())
        delta = res["elpd_loo"] - o["elpd_loo"] if args.pooled else o["elpd_loo"] - res["elpd_loo"]
        print(f"delta elpd against the other model: {abs(delta):.1f}")
        print("  (run both, then compare: a difference of a few units is not a difference)")
    return 0


def cmd_project(args) -> int:
    """Stochastic projections: when an introduction can establish, and what the next seasons hold."""
    from . import projections as pj

    study = Study.from_yaml(args.config)
    chain = np.load(_chain_path(study))
    draws = pj.posterior_triples(chain, args.draws, seed=study.mcmc.seed)
    setting = study.setting()
    year = args.year or study.season_start.year + 1
    print(f"{len(draws)} posterior draws, {args.workers} worker(s), projecting {year} onwards")
    print(f"importation {setting.imports_per_year:.0f} cases a year, population {setting.population:,.0f}")

    t0 = time.time()
    window = pj.window_of_vulnerability(draws, setting, year, s0=study.s0, workers=args.workers)
    print(f"  window of vulnerability done ({time.time() - t0:.0f} s)")
    season = pj.next_season(draws, setting, year, s0=study.s0, workers=args.workers)
    print(f"  next season done ({time.time() - t0:.0f} s)")
    accumulation = None
    if args.years > 1:
        accumulation = pj.accumulating_risk(draws, setting, year, n_years=args.years, s0=study.s0, workers=args.workers)
        print(f"  {args.years} seasons done ({time.time() - t0:.0f} s)")

    out = pj.summarise(window, season, accumulation)
    out["n_draws"] = len(draws)
    out["seconds"] = round(time.time() - t0, 1)
    out["provenance"] = _provenance(study, "project", {"year": year, "draws": len(draws)})
    _write(study, "projections", out)
    if out["peak_week"]:
        lo, hi = out["weeks_above_10_pct"] or (0, 0)
        print(f"\nmost dangerous week: {out['peak_week']} ({out['peak_week_probability_pct']}%)")
        print(f"weeks where one introduction has a 10% chance of establishing: {lo} to {hi}")
    for row in season:
        if row["imports"] == "x1" and row["policy"] == "as_observed":
            print(f"{row['climate']:<34} P(>= 50 cases) {row['p_ge50_pct']:>5.1f}%")
    return 0


def cmd_backtest(args) -> int:
    """Score forecasters against each other on the study's own weekly history."""
    from .forecasting import harness
    from .forecasting.models import DISPLAY_NAME, MODELS

    study = Study.from_yaml(args.config)
    # The same rows the harness will use, so the origin count printed here is the one it runs.
    panel = study.panel().dropna(subset=["total_cases"]).reset_index(drop=True)
    names = [m.strip() for m in args.models.split(",")] if args.models else list(MODELS)
    unknown = [m for m in names if m not in MODELS]
    if unknown:
        print(f"unknown model(s): {', '.join(unknown)}; available: {', '.join(MODELS)}")
        return 1
    horizons = [int(h) for h in args.horizons.split(",")]
    out_dir = study.output_dir / "backtest"

    n_origins = len(harness.origins(panel, args.min_train, args.step, horizons))
    if n_origins < 10:
        print(f"only {n_origins} origins after {args.min_train} weeks of burn-in and a step of {args.step}")
        print(f"the weekly history covers {len(panel)} weeks; a benchmark needs years, not one season")
        if n_origins == 0:
            return 1
    print(f"{len(panel)} weeks, {n_origins} origins, horizons {horizons}, {len(names)} model(s)")

    t0 = time.time()
    frames = []
    for name in names:
        frames.append(
            harness.run(
                panel,
                name,
                out_dir,
                horizons=horizons,
                min_train=args.min_train,
                step=args.step,
                seed=study.mcmc.seed,
                overwrite=args.overwrite,
            )
        )
    forecasts = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    if args.conformal:
        from .forecasting import conformal

        # Recalibration needs each model's own past errors, so it adds a row per forecast with
        # intervals rebuilt from them. The grouping key is a city in the published benchmark and
        # one study here.
        recalibrated = conformal.recalibrate(forecasts.assign(city="study"))
        recalibrated["fit_s"] = 0.0
        forecasts = pd.concat([forecasts, recalibrated.drop(columns=["city"])], ignore_index=True)
    board = harness.score(forecasts, reference=args.reference)
    board.to_csv(out_dir / "scoreboard.csv", index=False)
    # Skill against the horizon is the shape worth seeing: a model that wins at one week and
    # loses at eight is a different proposition from one that holds up.
    by_horizon = []
    for h in horizons:
        sub = harness.score(forecasts[forecasts.h == h], reference=args.reference)
        by_horizon.extend(
            {**row, "h": h, "display": DISPLAY_NAME.get(row["model"], row["model"])} for row in sub.to_dict("records")
        )
    _write(
        study,
        "backtest",
        {
            "reference": args.reference,
            "horizons": horizons,
            "origins": n_origins,
            "weeks": len(panel),
            "scoreboard": [
                {**row, "display": DISPLAY_NAME.get(row["model"], row["model"])} for row in board.to_dict("records")
            ],
            "by_horizon": by_horizon,
            "provenance": _provenance(study, "backtest"),
        },
    )

    print(f"\n{'model':<26}{'rel WIS':>9}{'WIS':>9}{'MAE':>9}{'cov50':>8}{'cov95':>8}")
    for row in board.itertuples():
        print(
            f"{DISPLAY_NAME.get(row.model, row.model):<26}{row.relative_wis:>9.2f}{row.mean_wis:>9.2f}"
            f"{row.mae:>9.2f}{row.cov50:>8.2f}{row.cov95:>8.2f}"
        )
    print(f"\nrelative to {args.reference}; below 1 is better. {time.time() - t0:.0f} s")
    print(f"wrote {out_dir / 'scoreboard.csv'} and one file per model beside it")
    return 0


def cmd_dashboard(args) -> int:
    """Build the interactive dashboard: one HTML file that opens with a double-click."""
    from . import dashboard as dash

    study = Study.from_yaml(args.config)
    chain = np.load(_chain_path(study))
    median = np.median(chain, axis=0)
    extras = {}
    for name, key in (
        ("scenarios", "scenarios"),
        ("projections", "projections"),
        ("posterior_summary", "summary"),
        ("backtest", "backtest"),
    ):
        path = study.output_dir / f"{name}.json"
        if path.exists():
            extras[key] = json.loads(path.read_text())
    n_cells = len(dash.TRANSMISSION) * len(dash.TIMING_DAYS) * len(dash.STRENGTH) * len(dash.TEMPERATURE)
    print(f"running the model {n_cells} times, once per cell of the slider grid")
    t0 = time.time()
    payload = dash.build(study, chain, median, extras)
    out_dir = Path(args.out) if args.out else study.output_dir / "dashboard"
    page = dash.write_page(payload, out_dir / f"{study.name}_dashboard.html")
    data = dash.write(payload, out_dir / "data.json")
    print(f"ran {n_cells} simulations in {time.time() - t0:.0f} s")
    print(f"wrote {page} ({page.stat().st_size / 1e6:.1f} MB)")
    print(f"      {data} ({data.stat().st_size / 1e6:.1f} MB), the same numbers without the page")
    print("open the HTML file in any browser. Nothing is loaded from the network and nothing leaves the machine.")
    return 0


def cmd_run(args) -> int:
    for step in (cmd_validate, cmd_fit, cmd_summarise, cmd_scenarios, cmd_figures):
        print(f"\n--- {step.__name__.removeprefix('cmd_')} ---")
        code = step(args)
        if code not in (0, None):
            return code
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="arbofit", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init", help="write a commented template study file")
    p.add_argument("config")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("multiseason", help="fit several seasons at once: was this one unusual?")
    p.add_argument("config")
    p.add_argument("--pooled", action="store_true", help="one potential for every season, the model to compare with")
    p.add_argument("--steps", type=int, help="override mcmc.steps")
    p.set_defaults(func=cmd_multiseason)

    p = sub.add_parser("project", help="stochastic projections of the seasons ahead")
    p.add_argument("config")
    p.add_argument("--draws", type=int, default=100, help="posterior draws per simulated unit")
    p.add_argument("--workers", type=int, default=1, help="processes; changes the time and no number")
    p.add_argument("--year", type=int, help="first year projected (default: the season after the fitted one)")
    p.add_argument("--years", type=int, default=4, help="how many seasons to run continuously")
    p.set_defaults(func=cmd_project)

    p = sub.add_parser("backtest", help="score forecasters on the study's weekly history")
    p.add_argument("config")
    p.add_argument("--models", help="comma-separated subset (default: all)")
    p.add_argument("--horizons", default="1,2,4,8,12", help="weeks ahead to score")
    p.add_argument(
        "--min-train", type=int, default=104, dest="min_train", help="weeks of history before the first origin"
    )
    p.add_argument("--step", type=int, default=4, help="weeks between origins")
    p.add_argument("--reference", default="persistence", help="model the others are scored against")
    p.add_argument("--overwrite", action="store_true", help="recompute instead of reading the cache")
    p.add_argument(
        "--conformal",
        action="store_true",
        help="also score a copy of each model with intervals rebuilt from its own past errors",
    )
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("dashboard", help="write the data file the interactive dashboard reads")
    p.add_argument("config")
    p.add_argument("--out", help="where to write it (default: output_dir/dashboard)")
    p.set_defaults(func=cmd_dashboard)

    for name, func, helptext in [
        ("validate", cmd_validate, "check the study file and the data it points at"),
        ("fit", cmd_fit, "sample the posterior and save the chain"),
        ("summarise", cmd_summarise, "posterior summary and remaining-season forecast"),
        ("scenarios", cmd_scenarios, "counterfactual control, prevention and climate"),
        ("figures", cmd_figures, "fit, R_T(t) and counterfactuals in one figure"),
        ("run", cmd_run, "validate, fit, summarise, scenarios and figures"),
    ]:
        p = sub.add_parser(name, help=helptext)
        p.add_argument("config")
        p.add_argument("--force", action="store_true", help="carry on despite validation problems")
        p.add_argument("--draws", type=int, default=400, help="posterior draws used by the summaries")
        p.add_argument("--steps", type=int, help="override mcmc.steps, for a quick look")
        p.add_argument("--walkers", type=int, help="override mcmc.walkers")
        p.set_defaults(func=func)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args) or 0
    except StudyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
