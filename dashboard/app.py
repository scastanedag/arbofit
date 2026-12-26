"""The live dashboard: the model itself behind a set of sliders.

The HTML dashboard that `arbofit dashboard` writes is a lookup table. It is instant, it opens
anywhere and it needs nothing installed, and in exchange it can only answer the questions that
were precomputed. This one runs the model while you watch. Every move of a slider integrates the
equations again, so the parameters are continuous, the combinations are unlimited, and anything
the model can do is reachable.

    pip install "arbofit[dashboard]"
    streamlit run dashboard/app.py -- --study examples/synthetic_city/synthetic_city.yaml

The study can also be chosen in the sidebar once the page is open. A fitted chain is used when one
exists beside the study file, which is what puts the posterior interval on the fitted panel; the
sliders work without it, starting from the priors' central values.

Written for a room with a projector in it. The numbers that matter are large, the controls are on
the left in the order a conversation tends to go, and every panel says what it is for.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from arbofit import dashboard as dash
from arbofit.mechanistic import stochastic as sto
from arbofit.mechanistic import transmission as tm
from arbofit.study import Study, StudyError

BLUE, VERMILION, GREEN, GRAY = "#0072B2", "#D55E00", "#009E73", "#9a9a9a"


def cli_default() -> str | None:
    """The --study argument, when streamlit was started with one after the bare --."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--study")
    known, _ = ap.parse_known_args(sys.argv[1:])
    return known.study


@st.cache_resource(show_spinner="Reading the study and its data")
def load(path: str) -> tuple[Study, np.ndarray | None]:
    """A study and its posterior chain, cached so that a slider does not re-read the files."""
    study = Study.from_yaml(path)
    chain_path = study.output_dir / f"chain_{study.name}.npy"
    chain = np.load(chain_path) if chain_path.exists() else None
    return study, chain


@st.cache_data(show_spinner=False)
def baseline(path: str) -> dict:
    """The fitted parameters, or sensible central values when there is no chain yet."""
    study, chain = load(path)
    model = study.calibration()
    if chain is not None:
        p = np.median(chain, axis=0)
    else:
        p = model.find_map(n_starts=4)
    rt_max, phi, theta, tc, k, d_mu, d_sd = model.unpack(p)
    return {
        "rt_max": float(rt_max),
        "phi": float(phi),
        "theta": float(theta),
        "tc": float(tc),
        "fitted": chain is not None,
        "vector": p.tolist(),
    }


def run_season(study: Study, rt_max: float, phi: float, theta: float, tc: float, d_t: float, s0: float) -> dict:
    """One deterministic season under the current settings of the sliders."""
    season = tm.Season(
        temperature=study.temperature_grid() + d_t,
        imports=study.imports_grid(),
        population=study.population,
    )
    return season.simulate(rt_max, phi, theta, tc, s0=s0, rho=study.reporting_ratio)


def weekly(values: np.ndarray) -> pd.Series:
    """Daily onsets collapsed to weeks, which is the resolution surveillance actually sees."""
    week = np.arange(len(values)) // 7
    return pd.Series(np.bincount(week, weights=values), name="cases")


def main() -> None:
    st.set_page_config(page_title="arbofit", page_icon="\N{MICROSCOPE}", layout="wide")
    st.sidebar.title("arbofit")
    default = cli_default() or "examples/synthetic_city/synthetic_city.yaml"
    path = st.sidebar.text_input("Study file", value=default, help="A YAML study file, as 'arbofit init' writes")
    if not Path(path).exists():
        st.error(f"{path} does not exist. Point the sidebar at a study file, or run `arbofit init`.")
        st.stop()
    try:
        study, chain = load(path)
        base = baseline(path)
    except StudyError as exc:
        st.error(str(exc))
        st.stop()

    st.title(study.location)
    labels, times, observed = study.report_series()
    total = int(observed.sum())
    cols = st.columns(4)
    cols[0].metric("Reported cases", f"{total:,}")
    cols[1].metric("Reports", len(observed))
    cols[2].metric("Population", f"{study.population:,.0f}")
    cols[3].metric("Season", f"{study.season_start.date()} to {study.season_end.date()}")
    if not base["fitted"]:
        st.warning(
            "No posterior chain beside this study file, so the sliders start from a quick optimisation "
            "rather than from a fit. Run `arbofit fit` for the real thing."
        )

    st.sidebar.header("Move one thing at a time")
    rt_mult = st.sidebar.slider("Transmission potential (x fitted)", 0.25, 3.0, 1.0, 0.05)
    shift = st.sidebar.slider("Response timing (days)", -42, 42, 0, 1, help="Negative is earlier")
    strength = st.sidebar.slider("Response strength (x fitted)", 0.0, 3.0, 1.0, 0.1)
    d_t = st.sidebar.slider("Temperature (\N{DEGREE SIGN}C)", -2.0, 4.0, 0.0, 0.25)
    s0 = st.sidebar.slider("Susceptible at the start", 0.1, 1.0, float(study.s0), 0.05)
    st.sidebar.caption(
        "Fitted values: R_T,max "
        f"{base['rt_max']:.2f}, control midpoint day {base['tc']:.0f}, intensity {base['theta']:.2f}."
    )

    theta = dash.scaled_control(base["theta"], strength)
    now = run_season(study, base["rt_max"] * rt_mult, base["phi"], theta, base["tc"] + shift, d_t, s0)
    ref = run_season(study, base["rt_max"], base["phi"], base["theta"], base["tc"], 0.0, study.s0)

    tab1, tab2, tab3 = st.tabs(["What if", "The season as it was", "The seasons ahead"])

    with tab1:
        a, b = st.columns([3, 1])
        curve = pd.DataFrame(
            {
                "as it happened": weekly(ref["reported_onsets"]),
                "with your settings": weekly(now["reported_onsets"]),
            }
        )
        a.line_chart(curve, color=[GRAY, BLUE], height=340, x_label="Week of the season", y_label="Reported cases")
        n_now, n_ref = now["reported_onsets"].sum(), ref["reported_onsets"].sum()
        change = 100 * (n_now / n_ref - 1) if n_ref else 0.0
        b.metric("Reported cases", f"{n_now:,.0f}", f"{change:+.0f}% against what happened")
        b.metric("Peak week", int(weekly(now["reported_onsets"]).idxmax()) + 1)
        b.metric("Infections", f"{now['infection_onsets'].sum():,.0f}")
        b.metric("Attack rate", f"{100 * now['infection_onsets'].sum() / study.population:.2f}%")
        st.caption(
            "Both curves are the same model at the same parameters, with only the sliders between them. "
            "Neither carries a credible interval: this panel is a sensitivity analysis, not a forecast."
        )

    with tab2:
        model = study.calibration()
        dates = study.season_start + pd.to_timedelta(np.arange(model.season.n_days), "D")
        if chain is not None:
            rng = np.random.default_rng(1)
            draws = chain[rng.choice(len(chain), size=min(300, len(chain)), replace=False)]
            expected = np.array([model.expected_reports(p)[0] for p in draws])
            lo, med, hi = np.percentile(expected, (2.5, 50, 97.5), axis=0)
            fit = pd.DataFrame({"reported": observed, "expected": med, "low": lo, "high": hi}, index=labels)
            st.line_chart(fit, height=320, x_label="Report", y_label="Cases per report")
            rt = np.array([model.season.simulate(*model.unpack(p)[:4], s0=model.s0)["rt"] for p in draws])
            bands = pd.DataFrame(
                np.percentile(rt, (2.5, 50, 97.5), axis=0).T, index=dates, columns=["2.5%", "median", "97.5%"]
            )
            st.line_chart(
                bands,
                height=280,
                x_label="Date",
                y_label="R_T(t)",
            )
            st.caption("Above one the epidemic grows. The date it crosses one is when the season turned.")
        else:
            st.info("Run `arbofit fit` on this study to see the fit and its uncertainty.")

    with tab3:
        st.write(
            "One infectious traveller arrives in a given week and nothing else is imported. "
            "The question is how often that single introduction grows into something."
        )
        n_draws = st.select_slider("Posterior draws per week", [10, 25, 50, 100], value=25)
        if st.button("Run the projection", type="primary"):
            if chain is None:
                st.error("This needs a fitted chain. Run `arbofit fit` first.")
            else:
                from arbofit import projections as pj

                with st.spinner(f"Simulating 52 weeks x {n_draws} draws"):
                    draws = pj.posterior_triples(chain, n_draws, seed=study.mcmc.seed)
                    rows = pj.window_of_vulnerability(draws, study.setting(), study.season_start.year + 1, s0=study.s0)
                frame = pd.DataFrame(rows).set_index("week")
                st.line_chart(
                    frame[["p_ge25_pct"]],
                    color=[VERMILION],
                    height=320,
                    x_label="Week the traveller arrives",
                    y_label="P(at least 25 local infections) (%)",
                )
                open_weeks = frame.index[frame.p_ge25_pct >= 10]
                if len(open_weeks):
                    st.success(
                        f"An introduction between weeks {open_weeks.min()} and {open_weeks.max()} has at "
                        "least a one-in-ten chance of establishing. Outside that window, introductions "
                        "mostly die out on their own."
                    )
                else:
                    st.info("No week reaches a one-in-ten chance: this place is hard to seed.")
        st.caption(f"Control policies available in the model: {', '.join(sto.CONTROL_POLICIES)}.")


if __name__ == "__main__":
    main()
