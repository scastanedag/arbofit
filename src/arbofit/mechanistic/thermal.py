"""Thermal performance curves of *Aedes aegypti* and dengue virus.

Every temperature-dependent quantity in the project comes from the posterior-mean trait fits of
Mordecai et al. (2017), PLoS Negl Trop Dis 11:e0005568. Each trait follows either a Brière curve,

    f(T) = c T (T - T0) sqrt(Tm - T),        T0 < T < Tm,

or a concave-down quadratic,

    f(T) = -c (T - T0) (T - Tm),             T0 < T < Tm,

and is zero outside its thermal limits. The relative basic reproduction number R0(T) combines the
traits through the Ross-Macdonald expression

    R0(T) = sqrt( a^2 b c exp(-mu/PDR) EFD pEA MDR / (N r mu^3) ),   mu = 1/lf,

where the human density N and recovery rate r are constants and drop out once R0(T) is divided by its
maximum. The optimum lies at 29.0 C and transmission is possible between 17.1 and 34.6 C.
"""

from __future__ import annotations

import numpy as np

# Trait parameters: (form, c, T0, Tm). "b" = Brière, "q" = quadratic.
TRAITS: dict[str, tuple[str, float, float, float]] = {
    "a": ("b", 2.02e-4, 13.35, 40.08),  # biting rate, 1/day
    "EFD": ("b", 8.56e-3, 14.58, 34.61),  # eggs per female per day
    "pEA": ("q", 5.99e-3, 13.56, 38.29),  # egg-to-adult survival probability
    "MDR": ("b", 7.86e-5, 11.36, 39.17),  # mosquito development rate, 1/day
    "lf": ("q", 1.48e-1, 9.16, 37.73),  # adult lifespan, days
    "b": ("b", 8.49e-4, 17.05, 35.83),  # vector competence, mosquito -> human
    "c": ("b", 4.91e-4, 12.22, 37.46),  # infection probability, human -> mosquito
    "PDR": ("b", 6.56e-5, 10.68, 45.90),  # parasite (virus) development rate = 1/EIP, 1/day
}


def briere(T: np.ndarray | float, c: float, T0: float, Tm: float) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    out = c * T * (T - T0) * np.sqrt(np.clip(Tm - T, 0.0, None))
    return np.where((T > T0) & (T < Tm), out, 0.0)


def quadratic(T: np.ndarray | float, c: float, T0: float, Tm: float) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    out = -c * (T - T0) * (T - Tm)
    return np.where((T > T0) & (T < Tm), out, 0.0)


def trait(name: str, T: np.ndarray | float) -> np.ndarray:
    """Value of a thermal trait at temperature ``T`` (degrees C)."""
    form, c, T0, Tm = TRAITS[name]
    return briere(T, c, T0, Tm) if form == "b" else quadratic(T, c, T0, Tm)


def r0_unnormalised(T: np.ndarray | float) -> np.ndarray:
    """Ross-Macdonald R0(T) up to a constant factor (N = r = 1)."""
    T = np.asarray(T, dtype=float)
    a, b, c = trait("a", T), trait("b", T), trait("c", T)
    efd, pea, mdr = trait("EFD", T), trait("pEA", T), trait("MDR", T)
    lf, pdr = trait("lf", T), trait("PDR", T)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        mu = 1.0 / lf
        val = a**2 * b * c * np.exp(-mu / pdr) * efd * pea * mdr / mu**3
    val = np.where(np.isfinite(val) & (lf > 0) & (pdr > 0), val, 0.0)
    return np.sqrt(np.clip(val, 0.0, None))


# The normalising constant and the thermal limits are computed once on a fine grid.
_GRID = np.arange(10.0, 40.0, 0.001)
_R0_GRID = r0_unnormalised(_GRID)
R0_MAX = float(_R0_GRID.max())
T_OPT = float(_GRID[_R0_GRID.argmax()])
T_MIN = float(_GRID[_R0_GRID > 0].min())
T_MAX = float(_GRID[_R0_GRID > 0].max())


def r0_relative(T: np.ndarray | float) -> np.ndarray:
    """R0(T) scaled to 1 at the thermal optimum."""
    return r0_unnormalised(T) / R0_MAX


def thermal_limits() -> tuple[float, float, float]:
    """Lower limit, upper limit and optimum of R0(T), in degrees C."""
    return T_MIN, T_MAX, T_OPT
