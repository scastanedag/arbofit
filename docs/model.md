# The transmission model, from equations to code

The equations here sit next to the lines that implement them, which is what you need to change
the model, check it, or satisfy yourself that the two agree. Nothing in the mechanism is specific
to a place: the biology is a set of laboratory thermal response curves, and everything that
differs between settings is read from the study file.

## State and equations

Humans follow SEIR with a two-stage Erlang latent period; female *Aedes aegypti* follow SEI with a
three-stage extrinsic incubation period. States are densities per human, so the human compartments
sum to one and the vector compartments sum to m(t), mosquitoes per human.

$$
\begin{aligned}
\frac{dS}{dt} &= -a b I_v S &
\frac{dE_1}{dt} &= a b I_v S - \sigma E_1 &
\frac{dE_2}{dt} &= \sigma (E_1 - E_2) \\
\frac{dI}{dt} &= \sigma E_2 - \gamma I &
\frac{dR}{dt} &= \gamma I & & \\
\frac{dS_v}{dt} &= B(t) - a c (I + I_{\mathrm{imp}}) S_v - \tilde\mu S_v &
\frac{dE_{v,1}}{dt} &= a c (I + I_{\mathrm{imp}}) S_v - (3\,\mathrm{PDR} + \tilde\mu) E_{v,1} & & \\
\frac{dE_{v,k}}{dt} &= 3\,\mathrm{PDR}\, E_{v,k-1} - (3\,\mathrm{PDR} + \tilde\mu) E_{v,k} \;\; (k=2,3) &
\frac{dI_v}{dt} &= 3\,\mathrm{PDR}\, E_{v,3} - \tilde\mu I_v & &
\end{aligned}
$$

`_rhs` in `src/arbofit/mechanistic/transmission.py` is these ten lines, compiled with numba.
The state vector is ordered `(S, E1, E2, I, R, Sv, Ev1, Ev2, Ev3, Iv)` and the integrator is
classical fourth-order Runge-Kutta at a step of 0.25 days, in `integrate` in the same file. States
are clipped at zero after each step, which matters only in the winter tail where the vector
population is near nothing.

The stage counts earn their place. An exponential latent period lets a fraction of infections
become infectious immediately, which inflates early growth; an Erlang period with two or three
stages gives a realistic generation interval at almost no extra cost.

## Temperature

Every vector trait is a function of daily mean temperature through the Brière and quadratic curves
fitted to laboratory data by Mordecai et al. (2017): biting rate $a$, the per-bite transmission
probabilities $b$ and $c$, the virus development rate PDR, adult lifespan, and the egg-to-adult
traits that set carrying capacity. `thermal.trait(name, T)` returns any of them and
`thermal.r0_relative(T)` the normalised thermal response.

One trait is rescaled. Laboratory adult mortality is far lower than field mortality, so $\mu$ is
scaled by a constant so that $\mu(27.5^\circ\mathrm{C}) = 0.11$ per day, a daily survival of 0.89,
which is what mark-release-recapture studies find. The thermal *shape* is untouched; only the level
moves. `KAPPA` in `transmission.py` is that constant.

Mosquito abundance is forced rather than modelled:

$$m(t) = m_0 \frac{K(T(t))}{K_{\max}} (1 - u(t)), \qquad u(t) = \frac{\theta}{1 + \exp\{-(t - t_c)/w\}}$$

with $K(T) = \mathrm{EFD} \cdot p_{EA} \cdot \mathrm{MDR} / \mu_{\mathrm{lab}}^2$ the thermal
carrying capacity, $\theta$ the maximum fractional reduction achieved by vector control, $t_c$ the
midpoint of its ramp and $w = 5$ days its steepness. Recruitment $B(t) = \mu m + \max(0, dm/dt)$ and
an extra mortality $\max(0, -dm/dt)/m$ hold the population on that target. This is a modelling
choice with consequences: it assumes the vector population tracks temperature without lag, so it
cannot represent a population that crashes and takes weeks to recover.

## Reproduction numbers

From the next-generation matrix over the infected compartments $(E_1, E_2, I, E_{v,1..3}, I_v)$,

$$\mathcal{R}_0 = \sqrt{\frac{a^2 b c\, m\, S_0}{\gamma \mu}\left(\frac{3\,\mathrm{PDR}}{3\,\mathrm{PDR} + \mu}\right)^3}, \qquad \mathcal{R}_T = \mathcal{R}_0^2$$

The square root is there because the matrix counts the two halves of the cycle, human to mosquito
and mosquito to human, as separate generations. $\mathcal{R}_T$, infections per human infection over
the full cycle, is what the paper reports. `type_reproduction_number` computes it and
`mechanistic/theory.py` derives $\mathcal{R}_0$ symbolically with sympy and checks that
the spectral abscissa of $F - V$ changes sign exactly where $\mathcal{R}_0$ crosses one, on a grid
from 18 to 34.5 °C.

The model is parameterised by $R_{T,\max}$, the value of $\mathcal{R}_T$ at the thermal optimum with
no control, because that is the quantity the data inform. `m0_from_rtmax` converts it to the
reference vector density the integrator needs.

## Observation model

Modelled infections become reported cases through a reporting ratio $\rho$ and a gamma onset-to-report
delay $F$ with mean $\mu_d$ and standard deviation $\sigma_d$:

$$\lambda_r = \sum_s \rho\, x_{\mathrm{inf}}(s)\,[F(t_r - s) - F(t_{r-1} - s)], \qquad y_r \sim \mathrm{NegBin}(\lambda_r, k)$$

`delay_kernel` builds the matrix and `Calibration.expected_reports` differences the cumulative curve
at the report times.

$\rho$ is fixed at 0.10 during fitting and that is not a detail. Case counts identify only the
product of $\rho$ and the transmission scale, so leaving $\rho$ free would leave the posterior
sliding along a ridge. The total number of infections is recovered afterwards by rescaling with
$\rho \sim \mathrm{Beta}(4, 36)$, which is where the wide interval on infections comes from.

## Parameters

| Symbol | Meaning | Value or prior | Where |
|---|---|---|---|
| $\sigma$ | rate of each human latent stage | $2/5.9$ per day | `transmission.SIGMA` |
| $\gamma$ | human recovery rate | $1/5$ per day | `transmission.GAMMA` |
| $\mu(27.5)$ | field adult mosquito mortality | 0.11 per day | `transmission.MU_FIELD_27_5` |
| $w$ | steepness of the control ramp | 5 days | `Season.simulate(width=)` |
| $\Delta t$ | integration step | 0.25 days | `transmission.DT` |
| $\log R_{T,\max}$ | transmission potential at the optimum | $\mathcal{N}(\log 3, 1)$ | `Priors.log_rt_max` |
| $\log \varphi$ | infectious-person-days per imported case | $\mathcal{N}(\log 10, 1.5)$ | `Priors.log_phi` |
| $\mathrm{logit}\,\theta$ | maximum reduction of vector abundance | $\mathcal{N}(0, 1.5)$ | `Priors.logit_theta` |
| $t_c$ | midpoint of the control ramp | $\mathcal{U}$ over `tc_bounds`, set per study | `Priors.tc_bounds` |
| $\log k$ | negative-binomial size | $\mathcal{N}(\log 20, 1.5)$ | `Priors.log_k` |
| $\mu_d, \sigma_d$ | reporting delay | $\mathcal{N}$(mean, standard error) from the study file | `DelayPrior` |
| $\rho$ | reporting ratio | fixed at 0.10; $\mathrm{Beta}(4,36)$ afterwards | `scenarios.posterior_summary` |
| $S_0$ | susceptible fraction at the start | set per study, 1.0 by default | `Calibration.s0` |

Everything from $\log R_{T,\max}$ down is in `Priors` and can be replaced per study; everything above
it is biology and is shared.

## The multi-season version

`mechanistic/multiseason.py` fits the same model to every season in the history table at once, with a
season-specific transmission potential

$$R_{T,\max}(y) = R_{T,\max} \exp(\tau z_y), \qquad z_y \sim \mathcal{N}(0, 1)$$

written non-centred, because a centred parameterisation of a hierarchy this shallow samples badly.
Each past season contributes its annual local and imported counts; the season under study
contributes its individual reports. The pooled alternative, one $R_{T,\max}$ for every season, is
the comparison that says whether the seasons differ at all. A difference of tens of elpd units
against a standard error of a few is decisive; where the difference is itself a few units, the
honest reading is that the seasons are indistinguishable.

## The stochastic version

`mechanistic/stochastic.py` is the same mechanism as a tau-leap process with integer states, used
for every question about chance: whether one introduction establishes, how large next season might
be, how risk accumulates over a decade. It is a separate implementation rather than a wrapper of
the deterministic one, which is a liability worth stating plainly, and it has a known consequence.
The deterministic model carries a continuous fractional imported infection where the stochastic
model carries an integer that is usually zero, so parameters fitted deterministically produce a
smaller season when run stochastically. The gap is not small: on a season with a few dozen
imported infections it can be a factor of several, with the deterministic median several times
the stochastic one.

Two things follow for anyone using the projections. A transmission potential fitted by `arbofit
fit` is a lower bound when it is carried into the stochastic model, and a projection built on it
is conservative. Anyone who needs the stochastic model to reproduce an observed season as its
median should measure the gap on their own data, by scaling the potential until the stochastic
median matches what was reported, and say which of the two numbers they are quoting.

## What the model cannot do

- **It has one patch.** The population is well mixed, however large the place is. There is no
  spatial structure and no metapopulation.
- **It has one serotype.** Cross-protection and enhancement are outside the fitted model.
- **The vector population has no memory.** Abundance follows temperature instantly.
- **Humans do not move.** Importation is an external forcing, not a flow between places.
- **Control is one logistic ramp.** A real campaign is a sequence of actions in different places.

Each of these is a reason the fitted $R_{T,\max}$ is an effective quantity for one place in one
season, and not a constant that transfers. What does transfer is the structure. The test worth
running is whether a model fitted in one place predicts the timing and size of an outbreak in
another with only the importation level refitted: a temperature response that survives that is
doing real work rather than absorbing the shape of one epidemic curve.
