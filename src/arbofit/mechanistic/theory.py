"""Analytic properties of the SEIR(2)-SEI(3) model at constant temperature.

Following the programme of Islam et al. (2024, Comput Biol Med 178:108707), we derive the basic
reproduction number with the next-generation matrix (van den Driessche & Watmough 2002), verify the
threshold property of the disease-free equilibrium (DFE) numerically, and compute normalised forward
sensitivity indices of R0 with respect to every parameter.

Infected compartments x = (E1, E2, I, Ev1, Ev2, Ev3, Iv). At the DFE (S = S0, Sv = m) new infections
and transfers are

    F = [[0,0,0, 0,0,0, a b S0],      V = diag-dominant transfer matrix with rates sigma (latent),
         [0]*7, [0]*7,                    gamma (recovery), k = 3 PDR (EIP stages) and mu (death);
         [0,0,a c m, 0,0,0,0],
         [0]*7, [0]*7, [0]*7]

and R0 = rho(F V^-1) = sqrt( a^2 b c m S0 (k/(k+mu))^3 / (gamma mu) ). The square of R0 is the type
reproduction number R_T used throughout the project. Theorem 2 of van den Driessche & Watmough gives
local asymptotic stability of the DFE when R0 < 1 and instability when R0 > 1; we check this by
computing the spectral abscissa of the Jacobian F - V on a grid of parameter values.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

from . import thermal
from . import transmission as tm

a, b, c, m, S0, sigma, gamma, k, mu = sp.symbols("a b c m S0 sigma gamma k mu", positive=True)
SYMBOLS = {"a": a, "b": b, "c": c, "m": m, "S0": S0, "sigma": sigma, "gamma": gamma, "k": k, "mu": mu}


def next_generation_matrices() -> tuple[sp.Matrix, sp.Matrix]:
    """F and V for x = (E1, E2, I, Ev1, Ev2, Ev3, Iv); k is the rate of each EIP stage (3 PDR)."""
    F = sp.zeros(7, 7)
    F[0, 6] = a * b * S0
    F[3, 2] = a * c * m
    V = sp.zeros(7, 7)
    V[0, 0] = sigma
    V[1, 0], V[1, 1] = -sigma, sigma
    V[2, 1], V[2, 2] = -sigma, gamma
    V[3, 3] = k + mu
    V[4, 3], V[4, 4] = -k, k + mu
    V[5, 4], V[5, 5] = -k, k + mu
    V[6, 5], V[6, 6] = -k, mu
    return F, V


def symbolic_r0() -> sp.Expr:
    """Spectral radius of F V^-1, simplified."""
    F, V = next_generation_matrices()
    K = sp.simplify(F * V.inv())
    eig = [sp.simplify(e) for e in K.eigenvals()]
    return sp.simplify(max(eig, key=lambda e: e.subs({s: 1 for s in SYMBOLS.values()})))


R0_CLOSED_FORM = sp.sqrt(a**2 * b * c * m * S0 * (k / (k + mu)) ** 3 / (gamma * mu))


def sensitivity_indices(expr: sp.Expr = R0_CLOSED_FORM) -> dict[str, sp.Expr]:
    """Normalised forward sensitivity index Upsilon_p = (dR0/dp) p / R0 for each parameter."""
    return {name: sp.simplify(sp.diff(expr, s) * s / expr) for name, s in SYMBOLS.items() if expr.has(s)}


def parameters_at(T: float, rt_max: float = 4.82, s0: float = 1.0) -> dict[str, float]:
    """Numerical parameter values at temperature T with the vector density implied by R_T,max."""
    av, bv, cv, pdr, muv, K = (float(x) for x in tm.vector_traits(T))
    mv = tm.m0_from_rtmax(rt_max) * K / tm.K_MAX
    return {"a": av, "b": bv, "c": cv, "m": mv, "S0": s0, "sigma": tm.SIGMA, "gamma": tm.GAMMA, "k": 3 * pdr, "mu": muv}


def numeric_r0(values: dict[str, float]) -> float:
    F, V = next_generation_matrices()
    subs = {SYMBOLS[n]: v for n, v in values.items()}
    K = np.array((F * V.inv()).subs(subs).evalf(), dtype=float)
    return float(np.max(np.abs(np.linalg.eigvals(K))))


def spectral_abscissa(values: dict[str, float]) -> float:
    """Largest real part of the eigenvalues of the linearised infected subsystem, F - V."""
    F, V = next_generation_matrices()
    J = np.array((F - V).subs({SYMBOLS[n]: v for n, v in values.items()}).evalf(), dtype=float)
    return float(np.max(np.linalg.eigvals(J).real))


def threshold_check(temperatures=None, rt_max: float = 4.82) -> list[dict]:
    """R0 and the sign of the spectral abscissa across temperatures (they must change sign together)."""
    if temperatures is None:
        temperatures = np.arange(18.0, 34.5, 0.5)
    rows = []
    for T in temperatures:
        v = parameters_at(float(T), rt_max)
        if v["a"] <= 0 or v["k"] <= 0 or v["mu"] <= 0 or v["m"] <= 0:
            continue
        r0 = numeric_r0(v)
        rows.append(
            {
                "T": float(T),
                "R0": r0,
                "R_T": r0**2,
                "spectral_abscissa": spectral_abscissa(v),
                "closed_form": float(R0_CLOSED_FORM.subs({SYMBOLS[n]: x for n, x in v.items()})),
            }
        )
    return rows


def thermal_elasticity(temperatures=None) -> np.ndarray:
    """d log R0(T) / d log T: how strongly transmission responds to warming at each temperature."""
    T = np.arange(18.0, 34.6, 0.1) if temperatures is None else np.asarray(temperatures, float)
    logr = np.log(np.clip(thermal.r0_relative(T), 1e-12, None))
    return np.gradient(logr, np.log(T))
