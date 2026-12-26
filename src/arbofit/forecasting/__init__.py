"""Scoring a forecast, and comparing forecasters on the same weeks.

The transmission model answers what happened and what would have happened. This answers a
different question: given a weekly case series, how well can the next weeks be predicted, and by
what. It holds proper scoring rules, conformal recalibration, a rolling-origin harness and six
forecasters that need nothing heavier than scikit-learn.

    panel      the weekly table, built from a study file, with causal features only
    models     the forecasters and the registry the harness looks them up in
    harness    rolling-origin evaluation and the scoreboard
    metrics    the weighted interval score, coverage, PIT and skill against a reference
    conformal  recalibration of intervals from the errors a model has already made
"""

from . import base, conformal, harness, metrics, models, panel

__all__ = ["base", "conformal", "harness", "metrics", "models", "panel"]
