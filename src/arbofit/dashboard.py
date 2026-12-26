"""The data behind the interactive dashboard.

The dashboard asks one question over and over: what would have happened, or what would happen, if
something were different. Answering it in the browser means the browser cannot run the model, so
the model is run here instead, once, over a grid of the four things a user is allowed to move:

    transmission      a multiplier on R_T,max, from half to twice what was fitted
    response timing   the control midpoint shifted from four weeks earlier to four weeks later
    response strength from no control at all to twice the intensity that was fitted
    temperature       the whole season shifted from one degree cooler to three warmer

Every cell of that grid is a full run of the deterministic model, and what comes out is the weekly
curve, the season total, the peak and the attack rate. The browser then just looks things up, so
moving a slider redraws instantly and the numbers are the model's, not an interpolation.

The grid is deliberately coarse in the dimensions where the answer is smooth and fine where it is
not. Timing is the one that matters most and gets the finest spacing, because a week of response
time is worth more than most of what else is on the panel.

A note on what the grid is not. Every cell is run at the posterior median, so the curves carry no
credible intervals: they say what the fitted model implies, not how sure it is. The uncertainty is
in the fitted panel, which carries the posterior predictive interval, and in the projections, which
run over the whole posterior. Read the sliders as a sensitivity analysis, not as a forecast.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .mechanistic import thermal
from .mechanistic import transmission as tm
from .study import Study

# The axes of the grid. Timing is in days, temperature in degrees Celsius, the other two are
# multipliers on what was fitted.
TRANSMISSION = [0.50, 0.65, 0.80, 0.90, 1.00, 1.15, 1.30, 1.60, 2.00]
TIMING_DAYS = [-28, -21, -14, -7, 0, 7, 14, 21, 28]
STRENGTH = [0.00, 0.50, 1.00, 1.50, 2.00]
TEMPERATURE = [-1.0, 0.0, 1.0, 2.0, 3.0]


def scaled_control(theta: float, strength: float) -> float:
    """Control intensity scaled by ``strength``, kept inside (0, 1).

    Control enters the model as the fraction of mosquitoes removed, so it cannot be scaled by
    multiplying it: twice 0.6 is 1.2, which is not a fraction. What survives control is 1 - theta,
    and applying the response twice over leaves (1 - theta) squared, so the scaled intensity is
    1 - (1 - theta) ** strength. Strength 0 is no control, 1 is what was fitted, 2 is doing it
    twice over.
    """
    if strength <= 0:
        return 0.0
    return float(np.clip(1.0 - (1.0 - theta) ** strength, 0.0, 0.999))


def grid(study: Study, median: np.ndarray, weekly: bool = True) -> dict:
    """Run the model once per cell and return the whole grid, ready to be read in a browser.

    ``median`` is the posterior median parameter vector from the fitted chain. The cells are
    returned in the order of the four axes above, flattened, so the browser indexes a cell with
    ``((i * len(TIMING) + j) * len(STRENGTH) + k) * len(TEMPERATURE) + l``.
    """
    model = study.calibration()
    rt_max, phi, theta, tc, _, delay_mean, delay_sd = model.unpack(median)
    base_temperature = study.temperature_grid()
    imports = study.imports_grid()
    n_weeks = int(np.ceil(study.n_days / 7))

    # The curve has to be on the same clock as the data it is drawn against. The model produces
    # onsets, surveillance produces reports, and the two are separated by the reporting delay,
    # which for most studies is two or three weeks. Binning onsets by week would draw a curve that
    # peaks before the cases it is being compared with, so the onsets are pushed through the
    # fitted delay first and the weekly totals are reports.
    report_times = np.arange(7.0, study.n_days + 7.0, 7.0)
    kernel = tm.delay_kernel(delay_mean, delay_sd, report_times, study.n_days)

    cells: list[dict] = []
    curves: list[list[float]] = []
    for d_t in TEMPERATURE:
        season = tm.Season(
            temperature=base_temperature + d_t,
            imports=imports,
            population=study.population,
            m_floor=0.0,
        )
        for mult in TRANSMISSION:
            for shift in TIMING_DAYS:
                for strength in STRENGTH:
                    sim = season.simulate(
                        rt_max * mult,
                        phi,
                        scaled_control(theta, strength),
                        tc + shift,
                        s0=study.s0,
                        rho=study.reporting_ratio,
                    )
                    onsets = sim["reported_onsets"]
                    by_week = np.diff(np.r_[0.0, kernel @ onsets])[:n_weeks]
                    total = float(by_week.sum())
                    peak = int(by_week.argmax()) if total > 0 else 0
                    cells.append(
                        {
                            "total": round(total, 1),
                            "peak_week": peak,
                            "peak_cases": round(float(by_week.max()), 1),
                            "attack_rate_pct": round(100 * float(sim["infection_onsets"].sum()) / study.population, 3),
                        }
                    )
                    if weekly:
                        curves.append([round(float(v), 2) for v in by_week])
    return {
        "axes": {
            "transmission": TRANSMISSION,
            "timing_days": TIMING_DAYS,
            "strength": STRENGTH,
            "temperature": TEMPERATURE,
        },
        "order": ["temperature", "transmission", "timing_days", "strength"],
        "cells": cells,
        "weekly": curves if weekly else [],
        "n_weeks": n_weeks,
        "baseline_index": _index_of(1.00, 0, 1.00, 0.0),
    }


def _index_of(mult: float, shift: int, strength: float, d_t: float) -> int:
    """Where one combination sits in the flattened grid, in the order ``grid`` writes it."""
    i = TEMPERATURE.index(d_t)
    j = TRANSMISSION.index(mult)
    k = TIMING_DAYS.index(shift)
    m = STRENGTH.index(strength)
    return ((i * len(TRANSMISSION) + j) * len(TIMING_DAYS) + k) * len(STRENGTH) + m


def fitted_panel(study: Study, chain: np.ndarray, n_draws: int = 400, seed: int = 1) -> dict:
    """The fit itself: what was reported, what the model expected, and R_T(t) with its interval."""
    model = study.calibration()
    rng = np.random.default_rng(seed)
    draws = chain[rng.choice(len(chain), size=min(n_draws, len(chain)), replace=False)]
    expected = np.array([model.expected_reports(p)[0] for p in draws])
    rt = np.array([model.season.simulate(*model.unpack(p)[:4], s0=model.s0)["rt"] for p in draws])
    dates = study.season_start + pd.to_timedelta(np.arange(model.season.n_days), "D")
    report_dates = study.season_start + pd.to_timedelta(model.report_times, "D")
    q = (2.5, 50, 97.5)
    return {
        "report_dates": [str(d.date()) for d in report_dates],
        "observed": [float(v) for v in model.observed],
        "expected": [[round(float(v), 2) for v in row] for row in np.percentile(expected, q, axis=0)],
        "dates": [str(d.date()) for d in dates],
        "rt": [[round(float(v), 3) for v in row] for row in np.percentile(rt, q, axis=0)],
        "temperature": [round(float(v), 2) for v in study.temperature_grid()[:: int(1 / tm.DT)]],
    }


def thermal_curve(lo: float = 12.0, hi: float = 40.0, step: float = 0.2) -> dict:
    """Relative transmission potential against temperature, the curve the whole model hangs on."""
    temps = np.arange(lo, hi + step, step)
    # The curve is the type reproduction number at equilibrium vector density, which is what the
    # season is driven by: the mosquito population responds to temperature (K) and so does every
    # stage of transmission inside the mosquito. Plotting K alone would peak several degrees
    # cooler and would not be the quantity the model integrates.
    k_rel = tm.vector_traits(temps)[5] / tm.K_MAX
    rel = tm.type_reproduction_number(temps, k_rel)
    rel = rel / rel.max()
    peak = float(temps[int(np.argmax(rel))])
    return {
        "temperature": [round(float(v), 2) for v in temps],
        "relative_r0": [round(float(v), 4) for v in rel],
        "optimum": peak,
        "traits": {name: [round(float(v), 4) for v in thermal.trait(name, temps)] for name in ("a", "b", "c", "PDR")},
    }


# ------------------------------------------------------------------------------------- geography
# Albers equal area, parameters chosen per call. A choropleth of rates drawn in degrees overstates
# east-west distances away from the equator and, worse, distorts the areas the eye uses to weigh
# the classes, so the rings are projected before they become paths.
def _albers(lon, lat, lat0, lon0, lat1, lat2):
    lon, lat = np.radians(lon), np.radians(lat)
    p1, p2, l0, f0 = np.radians([lat1, lat2, lon0, lat0])
    n = 0.5 * (np.sin(p1) + np.sin(p2))
    c = np.cos(p1) ** 2 + 2 * n * np.sin(p1)
    rho = np.sqrt(c - 2 * n * np.sin(lat)) / n
    rho0 = np.sqrt(c - 2 * n * np.sin(f0)) / n
    theta = n * (lon - l0)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


def geography(
    features: dict[str, list],
    layers: list[dict],
    *,
    names: dict | None = None,
    outline: dict | None = None,
    facts: dict | None = None,
    note: str = "",
    width: float = 640.0,
    standard_parallels: tuple[float, float] | None = None,
) -> dict:
    """A choropleth for the dashboard, as SVG paths and one or more value layers.

    ``features`` maps a key to a list of rings, each ring a sequence of (longitude, latitude).
    ``layers`` is a list of {id, label, values, unit, scale}, where ``scale`` is "linear" or
    "symlog"; the viewer switches between them. ``outline`` marks a subset, which is how a
    cluster or a set of affected units is shown on top of the fill. ``facts`` carries whatever
    should appear when the pointer is over a unit.

    The paths are built here rather than in the page so that the browser receives numbers it can
    draw directly, which keeps a self-contained file small enough to email.
    """
    lats = [pt[1] for rings in features.values() for ring in rings for pt in ring]
    lons = [pt[0] for rings in features.values() for ring in rings for pt in ring]
    lat0, lon0 = min(lats), (min(lons) + max(lons)) / 2
    p1, p2 = standard_parallels or (
        min(lats) + 0.25 * (max(lats) - min(lats)),
        min(lats) + 0.75 * (max(lats) - min(lats)),
    )

    projected = {}
    for key, rings in features.items():
        out = []
        for ring in rings:
            a = np.asarray(ring, float)
            x, y = _albers(a[:, 0], a[:, 1], lat0, lon0, p1, p2)
            out.append(np.c_[x, y])
        projected[key] = out

    xs = np.concatenate([r[:, 0] for rings in projected.values() for r in rings])
    ys = np.concatenate([r[:, 1] for rings in projected.values() for r in rings])
    span_x, span_y = float(np.ptp(xs)), float(np.ptp(ys))
    scale = width / span_x
    height = round(span_y * scale, 1)

    paths = {}
    for key, rings in projected.items():
        d = []
        for r in rings:
            px = (r[:, 0] - xs.min()) * scale
            py = (ys.max() - r[:, 1]) * scale  # SVG y grows downwards
            d.append("M" + "L".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, py, strict=True)) + "Z")
        paths[key] = "".join(d)

    # One kilometre in projection units is one over the earth's radius near the parallels.
    km_per_unit = 6371.0
    bar_km = next(k for k in (500, 200, 100, 50, 20, 10, 5) if k / km_per_unit * scale < width * 0.22)

    return {
        "paths": paths,
        "width": round(width, 1),
        "height": height,
        "names": names or {},
        "facts": facts or {},
        "outline": outline or {},
        "layers": layers,
        "scale_bar": {"km": bar_km, "px": round(bar_km / km_per_unit * scale, 1)},
        "note": note,
    }


def build(study: Study, chain: np.ndarray, median: np.ndarray, extras: dict | None = None) -> dict:
    """Everything the dashboard needs, in one object."""
    labels, _, observed = study.report_series()
    return {
        "study": {
            "name": study.name,
            "location": study.location,
            "population": study.population,
            "season": [str(study.season_start.date()), str(study.season_end.date())],
            "reported_total": int(round(float(observed.sum()))),
            "n_reports": int(len(observed)),
            "s0": study.s0,
            "reporting_ratio": study.reporting_ratio,
        },
        "fitted": fitted_panel(study, chain),
        "grid": grid(study, median),
        "thermal": thermal_curve(),
        **(extras or {}),
    }


TEMPLATE = Path(__file__).resolve().parent / "assets" / "dashboard_template.html"
PLACEHOLDER = "/*__ARBOFIT_DATA__*/"


def write(payload: dict, path: str | Path) -> Path:
    """Write the bundle as JSON, for anyone who wants the numbers rather than the page."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path


def write_page(payload: dict, path: str | Path, template: str | Path | None = None) -> Path:
    """Write one HTML file with the data inside it.

    Everything is in the one file on purpose. A page that fetches its data alongside cannot be
    opened by double-clicking it, because a browser refuses to read a local file from a local
    page, and the people this is for should not have to start a web server to look at a chart.
    One file also travels: it can be emailed to a health department or dropped in a shared folder
    and it still works, offline, with nothing installed.
    """
    template = Path(template) if template else TEMPLATE
    html = template.read_text()
    if PLACEHOLDER not in html:
        raise ValueError(f"{template} has no {PLACEHOLDER} placeholder to put the data in")
    # The JSON sits inside a <script> element, so the one sequence that could end that element
    # early has to be broken up. The escape is invisible to the parser that reads it back.
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html.replace(PLACEHOLDER, blob))
    return path
