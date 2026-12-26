"""Rolling-origin evaluation: the only honest way to compare forecasters.

At every origin week t0 each model is fitted on the rows up to t0 and issues 23 predictive
quantiles for t0 + h. Nothing after t0 is visible to it, so the comparison answers the question a
surveillance team has, which is how a model would have performed if it had been running at the
time, and not how well it describes a season it has already seen.

Results are cached per model, so a benchmark can be interrupted, resumed, or extended with
another model without recomputing anything.

The cost is origins x horizons x models fits. On a decade of weekly data that is a few thousand
fits, which is minutes for the baselines and tens of minutes for the random forest. ``step``
thins the origins when a first look is wanted.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import MEDIAN, QCOLS, coverage, pit, relative_wis, wis
from .models import MODELS

HORIZONS = [1, 2, 4, 8, 12]


def future_rows(panel: pd.DataFrame, i0: int, horizons: list[int]) -> pd.DataFrame | None:
    """The origin's feature vector repeated once per horizon, with the target week's calendar."""
    rows = []
    for h in horizons:
        j = i0 + h
        if j >= len(panel):
            continue
        r = panel.iloc[[i0]].copy()
        target = pd.Timestamp(panel.week_start_date.iloc[j])
        r["h"] = h
        r["target_date"] = target
        r["woy"] = int(target.isocalendar().week)
        r["target_doy"] = int(target.dayofyear)
        r["obs"] = panel.total_cases.iloc[j]
        rows.append(r)
    return pd.concat(rows, ignore_index=True) if rows else None


def origins(panel: pd.DataFrame, min_train: int, step: int, horizons: list[int]) -> list[int]:
    """Week indices to forecast from: every ``step`` weeks after ``min_train`` weeks of history.

    The burn-in matters. A model with a yearly lag and a two-year immunity proxy has nothing to
    fit on before then, and scoring it there measures the fallback rather than the model.
    """
    last = len(panel) - max(horizons)
    return [int(i) for i in range(min_train, last, step)]


def run(
    panel: pd.DataFrame,
    model: str,
    out_dir: Path,
    horizons: list[int] | None = None,
    min_train: int = 104,
    step: int = 4,
    seed: int = 20260501,
    overwrite: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Evaluate one model over the panel and cache its scored quantile forecasts."""
    horizons = horizons or HORIZONS
    path = Path(out_dir) / f"{model}.csv"
    if path.exists() and not overwrite:
        return pd.read_csv(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    panel = panel.dropna(subset=["total_cases"]).reset_index(drop=True)
    fn = MODELS[model]
    rng = np.random.default_rng(seed)
    records = []
    points = origins(panel, min_train, step, horizons)
    for n, i0 in enumerate(points):
        train, fut = panel.iloc[: i0 + 1], future_rows(panel, i0, horizons)
        if fut is None:
            continue
        tic = time.perf_counter()
        pred = fn(train, fut, horizons, rng)
        elapsed = time.perf_counter() - tic
        for h in horizons:
            sub = fut.loc[fut.h == h]
            q = np.sort(np.asarray(pred.get(h, np.nan), float))
            if len(sub) == 0 or q.shape != (len(QCOLS),) or not np.all(np.isfinite(q)):
                continue
            y = float(sub.obs.iloc[0])
            records.append(
                dict(
                    model=model,
                    origin=str(panel.week_start_date[i0].date()),
                    target=str(pd.Timestamp(sub.target_date.iloc[0]).date()),
                    h=h,
                    obs=y,
                    median=float(q[MEDIAN]),
                    wis=wis(q, y),
                    ae=abs(y - float(q[MEDIAN])),
                    cov50=coverage(q, y, 0.50),
                    cov95=coverage(q, y, 0.95),
                    pit=pit(q, y, rng=rng),
                    fit_s=round(elapsed, 3),
                    **dict(zip(QCOLS, q, strict=True)),
                )
            )
        if verbose and n % 10 == 0:
            print(f"  {model:24s} origin {n + 1:4d} of {len(points)}  {elapsed:6.2f} s", flush=True)
    df = pd.DataFrame(records)
    df.to_csv(path, index=False)
    return df


def score(forecasts: pd.DataFrame, reference: str = "persistence") -> pd.DataFrame:
    """One row per model: skill, calibration and cost, over the origins every model answered.

    Relative WIS is the number to read: the geometric mean, over the origins and horizons every
    model answered, of its weighted interval score divided by the reference model's. Below one is
    better than the reference. The geometric mean rather than the arithmetic one, because WIS is
    scale dependent and a weekly case series spans orders of magnitude: averaging raw scores lets
    the largest epidemic weeks decide the ranking on their own.
    """
    if forecasts.empty:
        return pd.DataFrame()
    common = forecasts.groupby(["origin", "h"]).model.nunique()
    keep = common[common == forecasts.model.nunique()].index
    matched = forecasts.set_index(["origin", "h"]).loc[keep].reset_index()

    matched = matched.assign(city="study")  # relative_wis matches on (city, origin, h)
    rel = relative_wis(matched, reference).set_index("model").rel_wis
    rows = []
    for name, g in matched.groupby("model"):
        rows.append(
            {
                "model": name,
                "n": len(g),
                "relative_wis": round(float(rel.get(name, np.nan)), 4),
                "mean_wis": round(float(g.wis.mean()), 4),
                "mae": round(float(g.ae.mean()), 4),
                "cov50": round(float(g.cov50.mean()), 3),
                "cov95": round(float(g.cov95.mean()), 3),
                "seconds_per_origin": round(float(g.groupby("origin").fit_s.first().mean()), 3),
            }
        )
    return pd.DataFrame(rows).sort_values("relative_wis").reset_index(drop=True)
