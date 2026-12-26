# What the tool writes

Everything lands in the `output_dir` named in the study file. This says what each file holds and
which number to quote.

```
output/
  chain_<name>.npy                    the posterior, one row per draw
  calibration.json                    diagnostics of the fit
  posterior_summary.json              the season: R_T(t), infections, forecast
  scenarios.json                      the counterfactuals
  multiseason_hierarchical.json       several seasons at once
  multiseason_pooled.json             the comparison model
  projections.json                    the seasons ahead
  <name>.png / .pdf                   the three-panel figure
  dashboard/<name>_dashboard.html     the interactive page
  dashboard/data.json                 the same numbers without the page
```

## chain_&lt;name&gt;.npy

A numpy array of shape (draws, 7). The columns are `log_rt_max`, `log_phi`, `logit_theta`, `tc`,
`log_k`, `delay_mean`, `delay_sd`, in that order, after burn-in and thinning. Everything
downstream reads this, so the expensive step runs once.

```python
import numpy as np

chain = np.load("output/chain_my_study.npy")
rt_max = np.exp(chain[:, 0])
print(np.percentile(rt_max, [2.5, 50, 97.5]))
```

## calibration.json

Whether the fit can be used at all.

| Field | What it is | What to accept |
|---|---|---|
| `rhat_max` | the worst rank-normalised split R-hat over the parameters | at most 1.01 |
| `ess_bulk_min` | the smallest bulk effective sample size | at least 400 |
| `converged` | both of the above | must be true |
| `acceptance` | mean sampler acceptance fraction | roughly 0.2 to 0.5 |
| `elpd_loo`, `se_elpd_loo` | leave-one-out predictive accuracy | only meaningful against another model |
| `pareto_k_max` | the worst Pareto diagnostic of the importance sampling | above 0.7 means the elpd is unreliable for some observations |
| `summary` | per-parameter posterior mean, interval, R-hat and ESS | |

`converged: false` is reported and the command exits with code 2. The estimates in that file are
not estimates of anything; they describe where the walkers happened to be.

A `pareto_k_max` above 0.7 does not invalidate the fit. It says that leave-one-out
cross-validation cannot be approximated reliably for at least one observation, usually the most
influential one, so an elpd comparison that turns on a few units should be checked by refitting
without those observations.

## posterior_summary.json

The season, as the model reconstructs it.

- `rt_max`: transmission potential at the thermal optimum, as (2.5%, 50%, 97.5%).
- `rt_on`: R_T on named dates, which is how to say what the reproduction number was in August.
- `rt_below_one`: the date R_T fell below one, with its interval. The epidemic was growing before
  it and shrinking after it.
- `control_midpoint` and `control_theta`: when control took effect and how much of the mosquito
  population it removed.
- `infections` and `attack_rate_pct`: total infections, which are several times the reported
  cases, and the fraction of the population they represent. These carry the uncertainty of the
  reporting ratio as well as of the fit, which is why their interval is wide.
- `foi_peak_per_100k_day` and `foi_peak_date`: the peak force of infection, the quantity to quote
  when someone asks how much risk a resident was under.
- `forecast`: reports still to come, as a median and an interval, with the weekly medians behind
  it. It assumes nothing changes.

## scenarios.json

One row per counterfactual, each the whole posterior re-run with one thing changed.

```json
{"scenario": "Control 14 days earlier", "reported": [112, 198, 341], "change_pct": [-63.0, -45.4, -11.7]}
```

`reported` is the season total in that world; `change_pct` is the change against the observed
world, as (2.5%, 50%, 97.5%). The interval is the part that matters: a scenario whose interval
crosses zero has not been shown to do anything.

Read these as the difference one change makes in the fitted model, with everything else held
where it was. They are not predictions of what a programme would achieve, because a real
programme changes more than one thing and does it imperfectly.

## multiseason_*.json

`tau` is the standard deviation of log transmission potential between seasons. Near zero means
the seasons are alike; large means they are not.

`season_effects` gives each year's potential relative to an average season, with an interval. A
year whose interval excludes one is a year that differed.

`elpd_loo` is what to compare between the hierarchical and the pooled fits. The difference is
only interpretable against its standard error, and a few units either way means the two models
are indistinguishable on these data.

## projections.json

- `window_of_vulnerability`: 52 rows, one per week. `p_ge25_pct` is how often one introduction in
  that week leads to at least 25 local infections; the `_reported` fields count reported cases
  instead, which is what surveillance would see and is roughly a tenth of the infections.
- `next_season`: the climate by importation by response grid, each cell with the probability of
  passing 10, 50 and 200 reported cases, the median season and the 95th percentile.
- `accumulating_risk`: the probability of at least one outbreak year, and the expected number of
  them, over several seasons run continuously.
- `peak_week` and `weeks_above_10_pct`: the most dangerous week and the span where an introduction
  has at least a one-in-ten chance of establishing. This is the calendar for surveillance.

Monte Carlo error is the thing to watch. With 100 draws a probability carries about 3 to 5
percentage points of noise at the 95 per cent level, so a four-point difference between two cells
is nothing. Raise the draws before reading a small difference.

## The figure

`<name>.png` and `.pdf` hold three panels: the fit against the observed reports, R_T(t) with its
credible interval, and the counterfactuals as a bar chart. The PDF has vector text and is the one
to put in a manuscript.

## Provenance

Every JSON file ends with a `provenance` block: the package version, the Python version and
platform, the time, the study as it was read, and a SHA-256 prefix of every input file. Two runs
that disagree can be compared field by field, and the checksums say whether the inputs were the
same data.
