# Tutorial

This walks through the whole tool twice: once on data that ship with it, and once on data you
bring. It assumes you can run a command in a terminal and edit a text file, and nothing else.

Each section says what you should see. When you see something different, [common
problems](#common-problems) at the end covers what usually causes it.

## 1. Install and check

```bash
git clone https://github.com/scastanedag/arbofit && cd arbofit
pip install -e ".[dev]"
pytest -q
```

The test suite takes about three minutes, most of it in two tests that run the stochastic model.
It should end with everything passing. If it does not, the output names the test, and an issue
with that output is more useful than one without.

```bash
arbofit --version
```

## 2. A season with a known answer

Real data never tell you what the right answer was. This example does.
`examples/synthetic_city/make_data.py` runs the model forward from parameters written at the top
of the file, adds the measurement noise the observation model assumes, and writes the three CSV
files a study needs.

```bash
python examples/synthetic_city/make_data.py
```

It prints the truth: transmission potential 3.6, control midpoint on day 128 of the season, a
reporting delay of 17 days, and the size of the season it produced.

Look at what it wrote. The formats are the formats your own data need.

```bash
head -3 examples/synthetic_city/data/local_cases.csv
# week_end,new_cases
# 2029-07-06,4
# 2029-07-13,1
```

Now check the study before fitting it:

```bash
arbofit validate examples/synthetic_city/synthetic_city.yaml
```

This reads every file, parses every date, and prints a summary of the study with any problems
underneath. Run it after every edit to the study file. It costs a second and it catches the
mistakes that otherwise surface an hour into a fit.

## 3. Fitting

```bash
arbofit fit examples/synthetic_city/synthetic_city.yaml --steps 4000
```

Four thousand steps take a few minutes and are enough to see the shape of the answer. You will get
something close to the truth and a line saying the chain has not converged, because 4000 steps
with 48 walkers is not enough for the convergence the tool insists on. That warning is the tool
working: it refuses to call a fit converged when R-hat is above 1.01 or the bulk effective sample
size is below 400, and it exits with code 2 so that a pipeline stops rather than carrying on.

Drop the `--steps` flag to run the 50000 steps the study file asks for. That takes about half an
hour and converges, with R-hat at 1.010 and a bulk effective sample size of 4475. Then:

```bash
python examples/synthetic_city/check_recovery.py
```

which prints the truth beside the posterior. All seven parameters land inside their 95%
intervals, and the widths are the lesson:

```
parameter    truth    median    95% interval
R_T,max        3.6      2.44    1.79 to 5.40
phi           14.0     36.36    6.71 to 85.89
t_c          128.0    150.78   78.29 to 182.41
delay mean    17.0     16.72   13.43 to 20.03
```

The reporting delay is pinned, because the shape of the reporting curve carries it directly.
Transmission potential is not, and the reason is in the row below it: a smaller R_T,max with more
seeding produces almost the same season as a larger R_T,max with less, so one season of reports
leaves the two trading off. The control midpoint is weaker still, spanning most of the window it
was given, because the decline of a season this size can be matched by control starting late and
biting hard or starting early and biting weakly.

None of that is a defect of the fit. It is what one season of case reports can say, and a tool
that returned a tight interval here would be lying. The next section is how to narrow it.

What the numbers mean:

- `R_T,max` is the transmission potential at the thermal optimum: how many human infections follow
  one human infection, through a whole mosquito generation, when temperature is ideal. Above one
  the epidemic can grow when the weather allows.
- `elpd` is the expected log predictive density from leave-one-out cross-validation. On its own it
  means nothing; it exists to compare two models fitted to the same observations.
- `R-hat` compares the variance between sampler chains with the variance within them. At 1.00 they
  have mixed. Above 1.01, they have not, and the posterior you are looking at is an artefact of
  where the walkers started.
- `bulk ESS` is how many independent draws the chain is worth. Four hundred is the floor for a
  stable 95% interval.

The chain is saved beside the study file. Everything after this reads it, so the expensive step
happens once.

## 4. Reading the season

```bash
arbofit summarise examples/synthetic_city/synthetic_city.yaml
```

This writes `posterior_summary.json` and prints the headline numbers: transmission potential,
total infections with a credible interval, the attack rate, the date R_T fell below one, and a
forecast of the reports still to come. Infections are always far above reported cases, because
most dengue infections are mild or inapparent and never reach surveillance. The ratio is the
`reporting_ratio` in the study file, which the model does not estimate.

```bash
arbofit scenarios examples/synthetic_city/synthetic_city.yaml
```

Every row is the whole posterior re-run with one thing changed, so each change comes with an
interval rather than a point. The rows that matter most in practice are the timing ones: control
seven, fourteen and twenty-one days earlier than it happened.

Both commands take seconds, because the sampling is already done.

## 5. The dashboard

```bash
arbofit dashboard examples/synthetic_city/synthetic_city.yaml
```

This runs the model 2025 times, once for each combination of four sliders, and writes one HTML
file with every result inside it. Open that file in a browser. Nothing is fetched from the
network and nothing leaves the machine, so it can be opened on a laptop with no connection or sent
to someone who will never install Python.

[docs/dashboard.md](dashboard.md) explains the four sliders and what the page can and cannot say.

## 6. Your own data

Three files, all plain CSV with a header row.

**Local cases.** One row per report, with the date the report covers and the cases in it. If your
series is a running total rather than new cases, say `cumulative: true` and the tool differences
it for you.

```csv
week_end,new_cases
2027-07-10,2
2027-07-17,5
2027-07-24,9
```

**Temperature.** Mean air temperature in degrees Celsius. Daily is best; weekly or monthly works
and is interpolated onto the model's grid. It has to be air temperature at the place the cases
are, not an anomaly, not a station index, and not a maximum.

```csv
date,tmean
2027-05-01,24.8
2027-05-02,25.1
```

**Travel-associated cases.** Imported infections by report date. Without them the model has no
source for the epidemic.

```csv
week_end,imported_cases
2027-06-05,1
2027-06-12,2
```

Then write the study file:

```bash
arbofit init my_study.yaml
```

The template is commented field by field. The four you must change are the name, the population,
the season window, and the three paths. Two deserve thought:

**The season window.** Start it a month or two before the first local case, so the epidemic has
somewhere to grow from, and end it after transmission has clearly stopped. A window that starts
too late forces the model to explain early cases with importation it cannot see.

**The control prior, `priors.tc_bounds`.** These are the first and last days of the season on
which reactive vector control could plausibly have begun, counted from the start of the window.
Set them from what you know about the response: when the first case was investigated, when
spraying started. Wide bounds are safe; bounds that exclude the truth are not.

Then:

```bash
arbofit validate my_study.yaml
arbofit fit my_study.yaml
```

## 7. Estimating the reporting delay

The model needs to know how long it takes for a case to go from symptom onset to a published
report. If you have a line list, the mean and standard deviation of (report date minus onset date)
is the answer, and the standard errors are those of the two estimates.

If you do not, and your surveillance system revises earlier months as late reports arrive, the
revisions contain the answer. Arrange the published reports as a table with one row per report and
one column per onset month, each cell the cumulative cases of that onset month known at that
report. That is a reporting triangle, and `arbofit.nowcast` fits a delay to it:

```python
import pandas as pd
from arbofit.nowcast import ReportingTriangle, estimate

table = pd.read_csv("reports_by_onset_month.csv")
tri = ReportingTriangle.from_table(
    table,
    report_date="report_date",
    month_columns={7: "onset_jul", 8: "onset_aug", 9: "onset_sep", 10: "onset_oct"},
)
out = estimate(tri, n_boot=200)
print(out["delay_mean_days"], out["delay_mean_ci95"])
print(out["delay_sd_days"], out["delay_sd_ci95"])
```

Put those four numbers in the `delay` block of the study file. The same fit gives you a nowcast of
how many cases have already occurred in each month, including the ones not yet reported, which is
usually the number a response needs and the published total is not.

A delay estimated while the epidemic is still growing is biased short, because the long delays have
not had time to be observed yet. Re-estimate as reports accumulate, by passing `through=` an
earlier date and watching whether the estimate drifts.

## 8. Was this season unusual?

The question behind most outbreak analyses is whether something changed, or whether the place was
always capable of this and happened to get unlucky. Answering it needs the quiet years.

Add two things to the study file: a history table with one row per year, and a monthly temperature
record covering those years.

```csv
year,local_cases,imported_cases
2017,5,23
2018,7,24
2027,7,24
2029,926,31
```

```yaml
data:
  history:
    path: data/annual_cases.csv
    year: year
    local: local_cases
    imported: imported_cases
  monthly_temperature:
    path: data/temperature_monthly.csv
    date: month
    value: tmean
```

Then fit the same transmission model to every year at once:

```bash
arbofit multiseason my_study.yaml            # a year-specific potential
arbofit multiseason my_study.yaml --pooled   # one potential for every year
```

The first allows each season its own transmission potential, drawn from a common distribution
whose spread the data estimate. The second forces one potential to serve every year. Comparing
their elpd says whether the seasons really differ. Where they do, the year-specific model wins by
tens of units and the outbreak year comes out several times an average season. The pooled model
cannot fit both the quiet years and the outbreak at once and splits the difference,
over-predicting the quiet years and under-predicting the outbreak, which is visible in its
expected counts year by year.

A year with zero local cases is not a wasted row. Those years are what establish that importation
alone does not produce an outbreak, which is the comparison the whole argument rests on.

## 9. The seasons ahead

```bash
arbofit project my_study.yaml --draws 100 --workers 4
```

Three experiments, all stochastic, all run over the posterior:

**The window of vulnerability.** One infectious traveller arrives in week w and nothing else is
imported. How often does that single introduction grow into at least 25 local infections? Repeated
for all 52 weeks, this is the calendar a surveillance team works to: the weeks where an
introduction can establish, and the weeks where it dies out on its own.

**Next season.** One whole season under four climates, three importation levels and, in the cell
that repeats the reference year, every response policy. This is where the value of an earlier
response appears as a probability rather than as a percentage change.

**Accumulating risk.** Several seasons run continuously, with immunity carried from one to the
next. A place that has never had a large outbreak stays almost entirely susceptible, so its risk
does not decline with time: it accumulates.

Cost is draws multiplied by units. A hundred draws over 52 weeks is 5200 simulations and a few
minutes on four cores. Start there, look at the answer, then raise the draws for the version you
will publish. `--workers` changes the wall-clock time and nothing else; the seeds depend on the
work unit and the draw index, never on the order the simulations happen to run in.

## 10. Can anything forecast it?

A separate question from everything above: given years of weekly counts, how well can the next
weeks be predicted, and by what. Point the study at a weekly series and run the benchmark.

```yaml
data:
  weekly_history:
    path: data/weekly_cases.csv
    date: week_start
    value: cases
```

```bash
arbofit backtest my_study.yaml --models persistence,climatology,glm_nb --horizons 1,4 --step 12
```

Seven forecasters are available, from persistence to a random forest on weekly growth. Each is
fitted at every origin on the weeks before it and scored on the weeks after, so the table says
what each model would have achieved had it been running at the time.

Read the relative WIS column first, and read it against persistence. A model that cannot beat
the last observed count is not worth deploying, and on a quiet series most models cannot, which
is itself the answer. [docs/backtesting.md](backtesting.md) covers the scores and the traps.

## 11. Repeating the whole thing

Everything writes its provenance: the package version, the configuration as it was read, the
seeds, and a SHA-256 checksum of every input file. To rerun an analysis someone else did, take
their study file and their data, and compare the checksums in `calibration.json`.

For a pipeline, `nextflow/main.nf` runs validate, fit and summarise as separate processes with
their own resources, which is how to fit several places at once on a cluster.

## Common problems

**"NOT CONVERGED" after a long fit.** Raise `mcmc.steps`, usually by doubling it. If R-hat stays
high after 100000 steps, the posterior is probably multimodal, which happens when the season window
is long and the control midpoint can sit in two places. Tighten `priors.tc_bounds` to the window
the response could actually have started in.

**The fit insists on a huge transmission potential.** Check the temperature units. A series in
Fahrenheit, or an anomaly rather than an absolute temperature, puts every day outside the thermal
window, and the model compensates with an implausible potential. `validate` warns when the season
mean is outside 10 to 35 degrees.

**Every scenario has an enormous credible interval.** Usually too few reports. Below about ten the
posterior stays close to the prior, and the honest conclusion is that the data do not identify the
season.

**"no imported cases" from validate.** The model will run, and the entire epidemic will be
attributed to one unexplained introduction at the start of the season. Supply travel-associated
cases if they exist anywhere, even as an annual total spread over the year.

**A date column will not parse.** Mixed formats in one file are handled, but ambiguous ones are
not: 03/04/2027 is two different days depending on where the file came from. Convert to
YYYY-MM-DD before you start.
