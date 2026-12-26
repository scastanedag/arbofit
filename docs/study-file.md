# The study file

Every field, what it does, and what happens when you get it wrong. `arbofit init` writes a
commented template; this is the reference behind it.

Paths are relative to the study file, so a study folder can be moved or shared whole.

## Required

```yaml
name: my_study                      # used in output filenames; keep it short and without spaces
location: Somewhere County          # free text, shown on figures and the dashboard
population: 850000                  # people at risk
season:
  start: 2027-05-01                 # day zero of the model
  end: 2027-12-31
```

The season window is the single field that most often needs a second thought. The model integrates
from `start` to `end` and every day index in the output counts from `start`. Open the window a
month or two before the first local case: an epidemic needs somewhere to grow from, and a window
that opens on the first case forces the model to explain it with importation it cannot see. Close
it after transmission has clearly stopped, which for a subtropical season usually means the end of
the calendar year.

`population` scales the depletion of susceptibles and nothing else. For a season that infects a
fraction of a per cent of a county, a 10 per cent error here moves nothing; for a small town where
a quarter of the population is infected, it matters.

## Data

```yaml
data:
  reports:
    path: data/local_cases.csv
    date: week_end                  # column holding the date of each report
    value: new_cases                # column holding the count
    cumulative: false               # true if the column is a running total
    separator: ","                  # for files that use ; or tab
  temperature:
    path: data/temperature.csv
    date: date
    value: tmean                    # mean air temperature, degrees Celsius
  imports:
    path: data/travel_cases.csv
    date: week_end
    value: imported_cases
    daily: false                    # true if there is already one row per day
```

**reports** is what the model is fitted to. One row per published report, dated by what the report
covers. Set `cumulative: true` if your series is a running total and the tool will difference it;
it refuses a cumulative series that goes down, which is almost always a sign of a revision that
needs handling before the data reach the model.

**temperature** drives everything. It must be mean air temperature in degrees Celsius at the place
the cases are. A maximum temperature series puts the whole season near or past the upper thermal
limit and the fit will compensate with a strange transmission potential. Daily is best; coarser
series are interpolated through the middle of each interval onto the model's quarter-day grid.
Values outside the span of the file are held at the nearest observation, and `validate` warns when
the season runs far past the end of the record.

**imports** is optional in the code and necessary in practice. Weekly or monthly rows are spread
evenly over the days they cover, which makes no claim about when in the interval a traveller
arrived. With `daily: true` the file is read straight onto the grid, one row per day, which is for
series you have already shaped yourself.

### Optional, for the rest of the tool

```yaml
  history:
    path: data/annual_cases.csv
    year: year
    local: local_cases
    imported: imported_cases
  monthly_temperature:
    path: data/temperature_monthly.csv
    date: month                     # "YYYY-MM" or any date inside the month
    value: tmean
```

```yaml
  weekly_history:
    path: data/weekly_cases.csv
    date: week_start
    value: cases
```

`weekly_history` is what `arbofit backtest` scores forecasters on: several years of weekly
counts, zeros included. The season's own `reports` describe one outbreak, which is one number to
score a forecaster with.

`history` is what `arbofit multiseason` fits, one row per year. Years with no local cases carry
real information and should be included.

`monthly_temperature` gives the projections their seasonal shape and the multi-season fit the
forcing of each past year. Use as long a record as you have: thirty years is the convention,
and under ten years the climatology carries the weather of the few years it contains into every
projected season.

```yaml
climatology_years: [1991, 2020]
```

restricts the average that defines a normal season to a reference period, while leaving later
years in the file for the multi-season fit. The anomalies the warm scenarios use are measured
against the same period, so a study that leaves this out compares its season against the whole
record including itself.

## The reporting delay

```yaml
delay:
  mean: 19.0                        # days from symptom onset to appearing in a report
  sd: 12.0
  mean_se: 1.0                      # uncertainty of those two estimates
  sd_se: 1.0
```

Required for fitting. From a line list, the mean and standard deviation of (report date minus
onset date). From a reporting triangle, `arbofit.nowcast` estimates all four; see the
[tutorial](tutorial.md#estimating-the-reporting-delay). Leaving out the standard errors defaults
them to a tenth of each value, which is loose enough not to drive the fit.

The delay is fitted, with these numbers as a prior. A delay that is too short makes the model
think the epidemic turned over later than it did.

## Epidemiological assumptions

```yaml
s0: 1.0                             # fraction susceptible when the season opens
reporting_ratio: 0.1                # fraction of infections that become reported cases
```

`s0` is not identifiable from case counts. A population half susceptible with twice the
transmission potential produces almost the same curve, so the data fix the product and nothing
else. Leave it at 1.0 unless serology says otherwise, and treat a fitted `R_T,max` as the product
rather than as intrinsic transmission.

`reporting_ratio` is fixed during fitting for the same reason: it multiplies the transmission
scale and leaving it free leaves the posterior sliding along a ridge. It rescales the burden and
nothing else. The default of 0.1 assumes about a quarter of infections are symptomatic and about
40 per cent of those are reported, which is where dengue serosurveys tend to land. Infections are
reported afterwards with a Beta(4, 36) distribution over this ratio, which is where their wide
interval comes from.

## The sampler

```yaml
mcmc:
  walkers: 64                       # at least twice the number of parameters
  steps: 30000
  burn_fraction: 0.4                # discarded from the start of each chain
  thin: 10
  seed: 17
```

The defaults converge on a well-identified single season of 15 to 30 reports. Fewer reports or a
long season need more steps. Raise `steps` first; more walkers explore no better and cost the same
in total.

The seed makes the fit reproducible. Two runs of the same study with the same seed return the same
chain, bit for bit.

## Priors

```yaml
priors:
  log_rt_max: [1.0986, 1.0]         # normal on log R_T,max: log(3), sd 1
  log_phi: [2.3026, 1.5]
  logit_theta: [0.0, 1.5]
  log_k: [2.9957, 1.5]
  tc_bounds: [92, 170]              # window in which control could have started, days
  rt_max_bounds: [1.0, 30.0]        # hard limits, outside which the posterior is zero
  delay_mean_bounds: [3.0, 40.0]
  delay_sd_bounds: [1.0, 30.0]
```

Every one has a default and most studies should leave them alone. The exception is `tc_bounds`,
the window in which reactive vector control could plausibly have begun, counted in days from the
start of the season. Left out, it becomes the middle 60 per cent of the season, which is a guess. Set it from what you know about the response: when the first case was
investigated, when spraying began, when the programme ended. Bounds that are too wide let the
control midpoint wander into a second mode and spoil convergence; bounds that exclude the truth
are worse, because the fit will press against the edge and say nothing about it.

## Output

```yaml
output_dir: results                 # relative to the study file
```

Everything lands here: the chain, the JSON summaries, the figures and the dashboard. Nothing is
ever written outside it.
