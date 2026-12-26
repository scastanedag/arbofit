"""What the seasons after the one you fitted could look like.

A calibrated season answers a question about the past. The question a public-health team actually
has is about next year: can one infected traveller start something, when in the year, how much
difference would an earlier response make, and how does the risk accumulate if nothing changes.
None of that can be read off a deterministic curve, because the beginning of an outbreak is a
handful of infections and chance decides whether they go anywhere. These three experiments run the
stochastic version of the same model, over the posterior, and count how often each thing happens.

    window_of_vulnerability  one introduction in week w, nothing else. Repeated for all 52 weeks.
    next_season              one whole season across climate x importation x response.
    accumulating_risk        several seasons in a row, sharing one susceptible pool.

Each takes the posterior draws from `arbofit fit` and the `Setting` that `Study.setting` builds, so
the place enters once and the experiments themselves know nothing about where it is.

The cost is the number of simulations: draws x units x scenarios. A hundred draws over 52 weeks is
5200 simulations and takes a few minutes on four cores; a thousand draws over the full grid is an
overnight job. Start small, look at the answer, then run it properly.
"""

from __future__ import annotations

import numpy as np

from .mechanistic import stochastic as st


def posterior_triples(chain: np.ndarray, n_draws: int, seed: int = 1) -> list[tuple[float, float, float]]:
    """Take ``n_draws`` draws of (R_T,max, phi, theta) from a chain written by ``arbofit fit``.

    The three are the parameters the stochastic model needs: transmission potential, the mosquito
    scale and how strongly control eventually bites. They are drawn together, without replacement,
    so each simulation uses one self-consistent posterior sample rather than three marginals.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(chain), size=min(n_draws, len(chain)), replace=False)
    out = []
    for p in chain[idx]:
        rt_max = float(np.exp(p[0]))
        phi = float(np.exp(p[1]))
        theta = float(1.0 / (1.0 + np.exp(-p[2])))
        out.append((rt_max, phi, theta))
    return out


def window_of_vulnerability(
    draws: list[tuple[float, float, float]],
    setting: st.Setting,
    year: int,
    s0: float = 1.0,
    warm: bool = True,
    policy: str = "as_observed",
    workers: int = 1,
    seed: int = 700000,
) -> list[dict]:
    """For each week of ``year``: if one infectious traveller arrives then, what follows?

    Nothing else is imported, so the answer isolates the calendar. The result is one row per week
    with the probability of any local transmission, of at least 25 local infections, and of the
    same thresholds counted in reported cases, which is what surveillance would see.
    """
    return st.window_of_vulnerability(
        draws, s0=s0, setting=setting, year=year, warm=warm, policy=policy, workers=workers, seed=seed
    )


def next_season(
    draws: list[tuple[float, float, float]],
    setting: st.Setting,
    year: int,
    s0: float = 1.0,
    workers: int = 1,
    seed: int = 900000,
) -> list[dict]:
    """One whole season of ``year`` under every combination of climate, importation and response.

    The grid is four climates (the climatology, a repeat of the reference year, and the climatology
    one and two degrees warmer) crossed with importation at half, one and twice the observed rate.
    The cell that repeats the reference year at observed importation is also run under every
    response policy, which is the comparison that answers "what would an earlier response buy us".
    """
    return st.next_season(draws, s0=s0, setting=setting, year=year, workers=workers, seed=seed)


def accumulating_risk(
    draws: list[tuple[float, float, float]],
    setting: st.Setting,
    year0: int,
    n_years: int = 4,
    s0: float = 1.0,
    workers: int = 1,
    seed: int = 1300000,
) -> dict:
    """Several seasons in a row, with immunity carried between them.

    A place that has never had an outbreak stays almost entirely susceptible, so the risk of a
    first one does not fall with time: it accumulates. Running the years continuously is the only
    way to see that, because each season starts from the susceptible pool the last one left.
    """
    return st.multi_year(draws, s0=s0, setting=setting, year0=year0, n_years=n_years, workers=workers, seed=seed)


def summarise(window: list[dict], season: list[dict], accumulation: dict | None = None) -> dict:
    """The three experiments in the shape the dashboard and the report both read."""
    peak = max(window, key=lambda r: r["p_ge25_pct"]) if window else None
    open_weeks = [r["week"] for r in window if r["p_ge25_pct"] >= 10]
    out = {
        "window_of_vulnerability": window,
        "next_season": season,
        "peak_week": peak["week"] if peak else None,
        "peak_week_probability_pct": peak["p_ge25_pct"] if peak else None,
        "weeks_above_10_pct": [min(open_weeks), max(open_weeks)] if open_weeks else [],
    }
    if accumulation is not None:
        out["accumulating_risk"] = accumulation
    return out
