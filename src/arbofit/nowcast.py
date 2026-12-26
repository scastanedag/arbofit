"""Reporting-delay estimation and nowcasting from a reporting triangle.

Many surveillance systems publish, in every report r, the cumulative number of cases by month of
symptom onset, C[r, m], and revise earlier months as late reports arrive. Those revisions are a
reporting triangle, and a triangle is enough to estimate the onset-to-report delay without ever
seeing a line list, which is what makes this usable on published data. We model a smooth daily
onset curve

    x(s) = exp( B(s) beta ),           B = cubic B-spline basis with 7 interior knots,

and a gamma delay F with mean mu_d and SD sd_d, so that

    E[C[r, m]] = sum_{s in month m, s <= t_r} x(s) F(t_r - s + 0.5).

Report-to-report increments are treated as Poisson, and a second-difference roughness penalty on beta
stabilises the onset curve where few reports constrain it. Uncertainty comes from a parametric
bootstrap of the increments. The fitted x(s) summed over a month is the nowcast: the number of onsets
that have already occurred, including those not yet reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.interpolate import BSpline


@dataclass
class ReportingTriangle:
    """Successive reports of the same onset months, with the spline basis the fit runs on."""

    days: np.ndarray  # days since the origin covered by the onset curve
    month: np.ndarray  # calendar month of each of those days
    report_times: np.ndarray  # days since the origin at the end of each report
    cumulative: np.ndarray  # (n_reports, n_months) cumulative cases by onset month
    basis: np.ndarray  # (n_days, n_basis) B-spline design
    months: tuple[int, ...]  # the onset months, in the column order of ``cumulative``
    origin: pd.Timestamp  # the day the onset curve starts

    @classmethod
    def from_table(
        cls,
        table: pd.DataFrame,
        report_date: str,
        month_columns: dict[int, str],
        origin: str | pd.Timestamp | None = None,
        through: str | pd.Timestamp | None = None,
    ) -> ReportingTriangle:
        """Build a triangle from one row per report and one column per onset month.

        table         : the published reports, most often read straight from a CSV.
        report_date   : the column holding the date each report was issued.
        month_columns : ``{7: "onset_jul", 8: "onset_aug", ...}``, cumulative cases by onset month.
        origin        : the first day the onset curve covers. Two weeks before the earliest onset
                        month is a safe default, and that is what is used when nothing is given.
        through       : fit as if the last report were this date, which is how you check whether an
                        estimate made early in the season would have been biased.

        The onset curve always runs to the date of the latest report in ``table``, so that an
        estimate made from fewer reports differs only in the information it uses.
        """
        d = table.copy()
        d[report_date] = pd.to_datetime(d[report_date])
        d = d.dropna(subset=list(month_columns.values())).sort_values(report_date).reset_index(drop=True)
        if d.empty:
            raise ValueError("the reporting triangle has no report with every onset month filled in")
        last = pd.Timestamp(d[report_date].max())
        if through is not None:
            d = d[d[report_date] <= pd.Timestamp(through)].reset_index(drop=True)
        months = tuple(sorted(month_columns))
        if origin is None:
            first_month = pd.Timestamp(year=last.year, month=months[0], day=1)
            origin = first_month - pd.Timedelta(days=14)
        origin = pd.Timestamp(origin)
        days = np.arange(0, (last - origin).days + 1)
        dates = origin + pd.to_timedelta(days, "D")
        inner = np.linspace(days[0], days[-1], 9)
        knots = np.r_[[inner[0]] * 3, inner, [inner[-1]] * 3]
        n_basis = len(knots) - 4
        basis = np.column_stack([BSpline(knots, np.eye(n_basis)[i], 3)(days) for i in range(n_basis)])
        return cls(
            days=days,
            month=dates.month.to_numpy(),
            report_times=np.array([(pd.Timestamp(x) - origin).days for x in d[report_date]], float),
            cumulative=d[[month_columns[m] for m in months]].to_numpy(dtype=float),
            basis=basis,
            months=months,
            origin=origin,
        )

    @property
    def n_basis(self) -> int:
        return self.basis.shape[1]

    def expected(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nb = self.n_basis
        mu, sd = np.exp(theta[nb]), np.exp(theta[nb + 1])
        shape, scale = (mu / sd) ** 2, sd**2 / mu
        x = np.exp(self.basis @ theta[:nb])
        E = np.zeros((len(self.report_times), len(self.months)))
        for r, t in enumerate(self.report_times):
            lag = t - self.days + 0.5
            F = np.where(lag > 0, stats.gamma.cdf(lag, shape, scale=scale), 0.0)
            for j, mo in enumerate(self.months):
                E[r, j] = np.sum(x * F * (self.month == mo))
        return E, x

    def penalised_nll(self, theta: np.ndarray, cumulative: np.ndarray, penalty: float = 1.0) -> float:
        E, _ = self.expected(theta)
        zero = np.zeros((1, len(self.months)))
        dC = np.diff(np.vstack([zero, cumulative]), axis=0)
        dE = np.clip(np.diff(np.vstack([zero, E]), axis=0), 1e-9, None)
        return -float(np.sum(dC * np.log(dE) - dE)) + penalty * float(np.sum(np.diff(theta[: self.n_basis], 2) ** 2))

    def fit(self, cumulative: np.ndarray | None = None, start: np.ndarray | None = None):
        cumulative = self.cumulative if cumulative is None else cumulative
        if start is not None:
            return optimize.minimize(
                self.penalised_nll, start, args=(cumulative,), method="L-BFGS-B", options=dict(maxiter=3000)
            )
        best = None
        for mu0, sd0 in [(8, 4), (14, 8), (20, 12), (26, 16)]:
            th = np.r_[np.full(self.n_basis, 0.5), np.log(mu0), np.log(sd0)]
            r = optimize.minimize(
                self.penalised_nll, th, args=(cumulative,), method="L-BFGS-B", options=dict(maxiter=6000)
            )
            if best is None or r.fun < best.fun:
                best = r
        return best


def estimate(tri: ReportingTriangle, n_boot: int = 200, seed: int = 2) -> dict:
    """Delay distribution and onset nowcast with parametric-bootstrap intervals.

    The two numbers a calibration needs are ``delay_mean_days`` and ``delay_sd_days``, which go
    into the study file as the delay prior. The nowcast by onset month is the other half: how many
    cases have already occurred in each month, including those not yet reported.
    """
    fit = tri.fit()
    E, x = tri.expected(fit.x)
    nb = tri.n_basis
    mu, sd = float(np.exp(fit.x[nb])), float(np.exp(fit.x[nb + 1]))
    rng = np.random.default_rng(seed)
    dE = np.clip(np.diff(np.vstack([np.zeros(len(tri.months)), E]), axis=0), 0, None)
    boot = []
    for _ in range(n_boot):
        Cb = np.cumsum(rng.poisson(dE), axis=0).astype(float)
        rb = tri.fit(Cb, start=fit.x)
        _, xb = tri.expected(rb.x)
        boot.append(
            [np.exp(rb.x[nb]), np.exp(rb.x[nb + 1])] + [xb[tri.month == mo].sum() for mo in tri.months] + [xb.sum()]
        )
    boot = np.array(boot)

    def ci(col):
        return np.percentile(boot[:, col], [2.5, 97.5]).round(2).tolist()

    shape, scale = (mu / sd) ** 2, sd**2 / mu
    return dict(
        n_reports=int(len(tri.report_times)),
        delay_mean_days=round(mu, 2),
        delay_mean_ci95=ci(0),
        delay_sd_days=round(sd, 2),
        delay_sd_ci95=ci(1),
        delay_p90_days=round(float(stats.gamma.ppf(0.9, shape, scale=scale)), 1),
        nowcast_by_onset_month={
            str(mo): dict(
                estimate=round(float(x[tri.month == mo].sum()), 1),
                ci95=ci(2 + j),
                reported=float(tri.cumulative[-1, j]),
            )
            for j, mo in enumerate(tri.months)
        },
        nowcast_total=dict(estimate=round(float(x.sum()), 1), ci95=ci(-1), reported=float(tri.cumulative[-1].sum())),
        onset_curve=pd.DataFrame({"date": tri.origin + pd.to_timedelta(tri.days, "D"), "onsets": x}),
    )
