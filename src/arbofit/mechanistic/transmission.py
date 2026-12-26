"""Temperature-forced Ross-Macdonald model for a dengue-like arbovirus in one population.

Humans follow an SEIR model with a two-stage (Erlang) latent period; female *Aedes aegypti* follow an
SEI model with a three-stage extrinsic incubation period (EIP). States are densities per human:

    dS/dt   = -a b Iv S
    dE1/dt  =  a b Iv S - sigma E1                dE2/dt = sigma (E1 - E2)
    dI/dt   =  sigma E2 - gamma I                 dR/dt  = gamma I
    dSv/dt  =  B(t) - a c (I + I_imp) Sv - mu* Sv
    dEvk/dt =  3 PDR (Ev_{k-1} - Evk) - mu* Evk   (k = 1, 2, 3; Ev0 := a c (I + I_imp) Sv / 3 PDR)
    dIv/dt  =  3 PDR Ev3 - mu* Iv

Mosquito abundance is forced rather than modelled: m(t) = m0 K(T(t)) / K_max (1 - u(t)), with the
thermal carrying capacity K(T) = EFD pEA MDR / mu_lab^2 of Mordecai et al. (2017). Recruitment
B(t) = mu m + max(0, dm/dt) and the extra mortality max(0, -dm/dt) / m keep the vector population on
its target. Vector control enters as u(t) = theta / (1 + exp(-(t - t_c) / w)).

Laboratory adult mortality is rescaled so that mu(27.5 C) = 0.11 per day (daily survival 0.89), the
value typical of field mark-release-recapture studies; the thermal *shape* is kept.

The type reproduction number of the human -> mosquito -> human cycle is

    R_T(t) = a^2 b c m(t) p_EIP(t) / (gamma mu(t)),   p_EIP = (3 PDR / (3 PDR + mu))^3,

i.e. the square of the Ross-Macdonald R0. The model is parameterised by R_T,max, the value of R_T at
the thermal optimum with no control, which is the quantity that the data inform.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy import special

from . import thermal

SIGMA = 2 / 5.9  # rate of each of the two latent stages; mean intrinsic incubation 5.9 d (Chan & Johansson 2012)
GAMMA = 1 / 5.0  # recovery rate; mean human infectious period 5 d
MU_FIELD_27_5 = 0.11
KAPPA = MU_FIELD_27_5 * float(thermal.trait("lf", 27.5))
DT = 0.25  # integration step (days); 4 RK4 steps per day


def vector_traits(T: np.ndarray | float):
    """Biting rate a, competences b and c, EIP rate, field mortality mu and capacity K at T."""
    T = np.asarray(T, dtype=float)
    a, b, c, pdr = (thermal.trait(n, T) for n in ("a", "b", "c", "PDR"))
    mu_lab = 1.0 / np.maximum(thermal.trait("lf", T), 1e-6)
    K = thermal.trait("EFD", T) * thermal.trait("pEA", T) * thermal.trait("MDR", T) / mu_lab**2
    return a, b, c, pdr, KAPPA * mu_lab, K


K_MAX = float(vector_traits(np.arange(10, 40, 0.01))[5].max())


def eip_survival(pdr, mu):
    """Probability of surviving the Erlang(3) extrinsic incubation period."""
    return (3 * pdr / (3 * pdr + mu)) ** 3


def type_reproduction_number(T, m):
    """R_T for vector density ``m`` (mosquitoes per human) at temperature ``T``."""
    a, b, c, pdr, mu, _ = vector_traits(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(mu > 0, a * a * b * c * m * eip_survival(pdr, mu) / (GAMMA * mu), 0.0)


def m0_from_rtmax(rt_max: float) -> float:
    """Reference vector density that gives R_T = ``rt_max`` at the thermal optimum."""
    a, b, c, pdr, mu, K = vector_traits(thermal.T_OPT)
    return float(rt_max * GAMMA * mu / (a * a * b * c * eip_survival(pdr, mu) * (K / K_MAX)))


# ------------------------------------------------------------------------------------------- solver
@njit(cache=True)
def _rhs(y, a, b, c, pdr, mu, m, dm, i_imp, bscale, extra_mortality):
    S, E1, E2, I, R, Sv, Ev1, Ev2, Ev3, Iv = y
    mu_total = mu + max(0.0, -dm) / max(m, 1e-12) + extra_mortality
    lam_h = a * b * bscale * Iv
    lam_v = a * c * bscale * (I + i_imp)
    k3 = 3.0 * pdr
    out = np.empty(10)
    out[0] = -lam_h * S
    out[1] = lam_h * S - SIGMA * E1
    out[2] = SIGMA * (E1 - E2)
    out[3] = SIGMA * E2 - GAMMA * I
    out[4] = GAMMA * I
    out[5] = mu * m + max(0.0, dm) - lam_v * Sv - mu_total * Sv
    out[6] = lam_v * Sv - (k3 + mu_total) * Ev1
    out[7] = k3 * Ev1 - (k3 + mu_total) * Ev2
    out[8] = k3 * Ev2 - (k3 + mu_total) * Ev3
    out[9] = k3 * Ev3 - mu_total * Iv
    return out


@njit(cache=True)
def _step_derivative(y, i, A, B, C, PDR, MU, M, DM, IMP, BS, XM, SUSC):
    k = _rhs(y, A[i], B[i], C[i], PDR[i], MU[i], M[i], DM[i], IMP[i], BS[i], XM[i])
    # vaccination (or any reduction of susceptibility) scales infection of S only
    k[0] *= SUSC[i]
    k[1] = -k[0] - SIGMA * y[1]
    return k


@njit(cache=True)
def integrate(y0, A, B, C, PDR, MU, M, DM, IMP, BS, XM, dt, SUSC):
    """Classical fourth-order Runge-Kutta on a fixed grid; states are clipped at zero."""
    n = A.shape[0]
    Y = np.empty((n, 10))
    onset = np.zeros(n)
    lam = np.zeros(n)
    y = y0.copy()
    for i in range(n):
        Y[i] = y
        onset[i] = SIGMA * y[2]
        lam[i] = A[i] * B[i] * BS[i] * y[9]
        k1 = _step_derivative(y, i, A, B, C, PDR, MU, M, DM, IMP, BS, XM, SUSC)
        k2 = _step_derivative(y + 0.5 * dt * k1, i, A, B, C, PDR, MU, M, DM, IMP, BS, XM, SUSC)
        k3 = _step_derivative(y + 0.5 * dt * k2, i, A, B, C, PDR, MU, M, DM, IMP, BS, XM, SUSC)
        k4 = _step_derivative(y + dt * k3, i, A, B, C, PDR, MU, M, DM, IMP, BS, XM, SUSC)
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        for j in range(10):
            if y[j] < 0.0:
                y[j] = 0.0
    return Y, onset, lam


# ------------------------------------------------------------------------------------------ forcing


class Season:
    """One transmission season on a fixed temperature and importation forcing.

    Parameters
    ----------
    temperature : temperature on the integration grid (degrees C), one value every ``dt`` days.
    imports     : imported infections per day, one value per day of the season. Zero everywhere
                  means the season has no introductions and nothing can start, which is almost
                  never what a user wants; `Study.imports_grid` builds this from a case file.
    population  : human population size.
    m_floor     : floor on m(t) as a fraction of its peak. Needed for full-year runs, where K(T) nearly
                  vanishes in winter and the implicit extra-mortality term becomes stiff.
    """

    def __init__(
        self,
        temperature: np.ndarray,
        imports: np.ndarray | None,
        population: float,
        dt: float = DT,
        m_floor: float = 0.0,
    ):
        self.T = np.asarray(temperature, float)
        self.t = np.arange(len(self.T)) * dt
        self.dt = dt
        self.n_days = int(round(len(self.t) * dt))
        self.imports = np.zeros(self.n_days) if imports is None else np.asarray(imports, float)
        self.population = population
        self.m_floor = m_floor
        self.a, self.b, self.c, self.pdr, self.mu, K = vector_traits(self.T)
        self.k_rel = K / K_MAX
        self.day_index = np.minimum(np.floor(self.t).astype(int), self.n_days - 1)

    def simulate(
        self,
        rt_max: float,
        phi: float,
        theta: float,
        tc: float,
        width: float = 5.0,
        rho: float = 0.1,
        s0: float = 1.0,
        m_mult=1.0,
        bscale=1.0,
        extra_mortality=0.0,
        susceptibility_reduction=0.0,
    ) -> dict:
        """Run the model and return daily summaries.

        ``phi`` scales imported cases into imported infectious-person-days, ``theta`` and ``tc`` are
        the strength and midpoint (days since season start) of vector control, ``rho`` is the
        reporting ratio. ``m_mult``, ``bscale``, ``extra_mortality`` and ``susceptibility_reduction``
        may be scalars or arrays on the integration grid and implement the intervention scenarios.
        """
        n = len(self.t)
        u = theta / (1 + np.exp(-np.clip((self.t - tc) / width, -60, 60)))
        m0 = m0_from_rtmax(rt_max)
        m = m0 * self.k_rel * (1 - u) * m_mult
        m = np.maximum(m, max(self.m_floor * m0 * float(self.k_rel.max()), 1e-12))
        dm = np.gradient(m, self.dt)
        i_imp = phi * self.imports[self.day_index] / GAMMA / self.population

        def grid(x):
            return np.broadcast_to(np.asarray(x, float), (n,)).copy()

        y0 = np.zeros(10)
        y0[0], y0[4], y0[5] = s0, 1.0 - s0, m[0]
        Y, onset, lam = integrate(
            y0,
            self.a,
            self.b,
            self.c,
            self.pdr,
            self.mu,
            m,
            dm,
            i_imp,
            grid(bscale),
            grid(extra_mortality),
            self.dt,
            1.0 - grid(susceptibility_reduction),
        )
        per_day = int(round(1 / self.dt))
        # A sampler exploring the tails will try parameter values that infect more people than
        # exist, and the multiplication by the population then overflows to infinity. Those draws
        # get a log likelihood of minus infinity and are rejected a moment later, so the overflow
        # is part of working normally and the warning it would print is noise.
        with np.errstate(over="ignore", invalid="ignore"):
            onsets = onset.reshape(self.n_days, per_day).mean(1) * self.population
        bs = grid(bscale)
        return dict(
            infection_onsets=onsets,
            reported_onsets=rho * onsets,
            foi=lam.reshape(self.n_days, per_day).mean(1),
            rt=(type_reproduction_number(self.T, m) * bs**2)[::per_day],
            states=Y[::per_day],
            m=m[::per_day],
        )


# --------------------------------------------------------------------------- observation model
def delay_kernel(delay_mean: float, delay_sd: float, report_times: np.ndarray, n_days: int) -> np.ndarray:
    """W[r, s] = P(onset on day s is reported by time t_r), gamma onset-to-report delay.

    ``n_days`` is the length of the season the onsets come from, so that the matrix lines up with
    the simulated onset series it will multiply.
    """
    shape, scale = (delay_mean / delay_sd) ** 2, delay_sd**2 / delay_mean
    lag = np.asarray(report_times)[:, None] - (np.arange(n_days) + 0.5)[None, :]
    return np.where(lag > 0, special.gammainc(shape, np.clip(lag, 0, None) / scale), 0.0)
