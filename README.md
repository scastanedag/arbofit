# arbofit

#Sergio Castaneda, Paula Castaneda, Juan David Ramirez


Fit a temperature-driven transmission model to local arbovirus case reports, find out what would
have changed the outbreak, and project what the seasons ahead could bring.

The model is a stochastic SEIR-SEI system whose mosquito side is driven by temperature through
published laboratory thermal trait curves. None of that biology is fitted to the case data, which
is what lets the model travel: the equations describe *Aedes aegypti* and a dengue-like virus
anywhere, and everything specific to a place lives in one configuration file. Around the model
sit a command-line tool, a reproducible workflow and two dashboards for people who have to decide
something.

It answers five questions:

1. What was the transmission potential of this outbreak, and when did control bring it under one?
2. How many infections were there, given that surveillance sees a fraction of them?
3. What would have changed the outcome: earlier control, stronger control, fewer importations, a
   cooler season?
4. What is the risk next year, in which weeks, and how does it accumulate over a decade?
5. Given years of weekly counts, can the coming weeks be forecast at all, and by what?

## What you need

Two series, both of which most surveillance systems already publish.

| Series | What it is | How often |
|---|---|---|
| Local cases | Locally acquired cases by the date of each report | Weekly or monthly |
| Temperature | Mean air temperature in degrees Celsius at the same place | Daily, weekly or monthly |

A third, travel-associated cases, is optional in the code and close to essential in practice: with
no imported cases the model has nothing to start the epidemic from and will put the whole season
down to a single unexplained introduction. Two more unlock the rest of the tool: a table of how
many local and imported cases each earlier year recorded, and a long monthly temperature record for
the projections.

You also need the onset-to-report delay, as a mean and a standard deviation in days. If your
surveillance system revises earlier months as late reports arrive, `arbofit` can estimate the delay
from those revisions; see [the tutorial](docs/tutorial.md#estimating-the-reporting-delay).

## Install

```bash
pip install git+https://github.com/scastanedag/arbofit
```

From a clone, with the test suite:

```bash
git clone https://github.com/scastanedag/arbofit && cd arbofit
pip install -e ".[dev]"
pytest
```

Python 3.12 or newer, which is what ArviZ 1.x requires and the convergence diagnostics are read
through it. The heavy lifting runs through numba, so the first simulation of a session spends a
few seconds compiling and every one after that is fast.

## Five minutes

The repository ships a city with a known answer. `examples/synthetic_city/make_data.py` invents a
place, gives it thirty-one years of weather and thirteen seasons of dengue, and writes the files a
study needs. The outbreak season comes out of the same model the tool fits, from the parameters
written at the top of that file, so you can watch the tool recover them. No surveillance data are
involved, here or anywhere else in the repository.

```bash
python examples/synthetic_city/make_data.py
arbofit validate examples/synthetic_city/synthetic_city.yaml
arbofit fit      examples/synthetic_city/synthetic_city.yaml --steps 4000
```

The fit prints the transmission potential it found, the convergence diagnostics, and a warning if
4000 steps were not enough. The truth is R_T,max = 3.6, with control reaching half its effect on
day 128 of the season. Run it at the 50000 steps the study file asks for, about half an hour, and
`python examples/synthetic_city/check_recovery.py` puts the posterior beside the truth parameter
by parameter. All seven land inside their 95% intervals, and two of those intervals are wide on
purpose: transmission potential and the seeding scale trade off against each other, so one season
of reports cannot separate them. The quiet years in the history table are what break that tie,
which is what `arbofit multiseason` is for.

Then the rest of the pipeline, which reads the chain the fit left behind and takes seconds:

```bash
arbofit summarise examples/synthetic_city/synthetic_city.yaml
arbofit scenarios examples/synthetic_city/synthetic_city.yaml
arbofit dashboard examples/synthetic_city/synthetic_city.yaml
```

The last command writes one HTML file. Open it in any browser, with or without a network
connection, and move the sliders.

## Your own study

```bash
arbofit init my_study.yaml      # a commented template
# point it at your CSV files, set the population and the season
arbofit validate my_study.yaml  # checks the files before anything expensive starts
arbofit run my_study.yaml       # validate, fit, summarise, scenarios, figures
```

`validate` is the command worth running first and often. It reads every file the study points at,
checks that the columns exist and the dates parse, and says what is wrong in sentences that name
the file and the column. A four-hour fit that dies on a missing column in its last minute is the
failure this command exists to prevent.

## The commands

| Command | What it does | Time |
|---|---|---|
| `init` | Write a commented template study file | Instant |
| `validate` | Check the study file and the data it points at | Seconds |
| `fit` | Sample the posterior and save the chain | 20 to 60 minutes |
| `summarise` | R_T(t), infections, attack rate, remaining-season forecast | Seconds |
| `scenarios` | Counterfactual control, prevention, importation and climate | A minute |
| `multiseason` | Fit every year in the history table at once | Hours |
| `project` | Stochastic projections of the seasons ahead | Minutes to hours |
| `figures` | The fit, R_T(t) and the counterfactuals in one figure | Seconds |
| `backtest` | Score forecasters against each other on the weekly history | Minutes to an hour |
| `dashboard` | One self-contained HTML file with the model inside it | A minute |
| `run` | Everything except the multi-season fit and the projections | An hour |

Each command writes to the `output_dir` named in the study file, together with the package version,
the configuration as it was read, the seeds, and a checksum of every input file.

`run` stops where `fit` stops. A fit that does not converge exits with code 2, so the summaries
are never produced from a chain that has not mixed.

## Forecasting, and scoring the forecast

`arbofit backtest` runs seven forecasters over a weekly case series by rolling origin: at each
origin a model sees only the weeks before it and predicts 1, 2, 4, 8 and 12 weeks ahead. They are
scored with the weighted interval score, with coverage and with the probability integral
transform, and ranked against persistence.

The forecasters are a naive baseline, a seasonal baseline, SARIMA, a negative-binomial GLM, a
time-series SIR, a renewal projection and a random forest on weekly growth. They need nothing
heavier than scikit-learn. [docs/backtesting.md](docs/backtesting.md) explains how to read the
table and why rolling origin is the only comparison worth making.

## What the model is

A stochastic compartmental model of humans and mosquitoes, with the mosquito side driven by
temperature through six laboratory trait curves (biting rate, two transmission probabilities, the
extrinsic incubation rate, adult lifespan, and per-mosquito production of new adults). Humans move
through susceptible, two exposed stages, infectious and recovered; mosquitoes through susceptible,
three exposed stages and infectious, the three stages giving the extrinsic incubation period a
gamma distribution rather than an exponential one.

The quantity the fit estimates is the type reproduction number at the thermal optimum, R_T,max:
how many human infections follow one human infection, through a full mosquito generation, when
temperature is at its best for transmission. Everything else about the season follows from the
temperature record. Vector control enters as a logistic reduction in the mosquito population with
a midpoint the data estimate, which is how the tool can say when control took effect without being
told.

[docs/model.md](docs/model.md) gives the equations, the trait curves and their sources, the
observation model, and the priors, each mapped to the function that implements it.

## What it will not do

It fits one place at a time. There is no spatial coupling between counties, no serotype structure,
and no explicit vaccination. Prior immunity is a single number you supply, because case counts
cannot separate it from transmission intensity: a population half susceptible with twice the
transmission potential produces almost the same curve. The tool will fit either and tell you the
product is what the data identify. Only serology can break that tie.

The projections assume the place stays as it is. They carry the posterior uncertainty of the fit
and the chance of what the epidemic does next, and nothing about a new serotype arriving, a vector
control programme being funded, or the population changing.

## Reproducibility

Two runs of the same fit with the same seed return the same chain, bit for bit. That is worth
stating because it does not come for free: emcee takes its proposals from numpy's global random
state unless told otherwise, so a fit that looks seeded can still move between runs. The sampler
here is seeded explicitly and `tests/test_calibration.py` checks it.

The projections carry the same guarantee across processes. Their seeds are a function of the work
unit and the posterior draw index rather than of a running counter, so `--workers 8` buys
wall-clock time and changes no number. One test runs the same experiment serially and in parallel
and compares the arrays.

The mechanism is pinned by the synthetic example. Its data are generated from known parameters,
so `tests/test_calibration.py` can check the forcing, the integrator, the delay kernel and the
observation model together: the expected reports at the generating parameters have to reproduce
the counts that came out of them.

## The dashboards

![The what-if tab of the dashboard: four sliders, the weekly curve and the season total](docs/images/dashboard.png)

Two, for two situations.

`arbofit dashboard` writes a single HTML file with the model's answers already inside it. It opens
by double-clicking, needs nothing installed, works offline, and can be emailed to a health
department. Four sliders move transmission, the timing and strength of the response, and
temperature; the curve and the totals follow. Behind it are 2025 runs of the model, one per
combination, so the numbers are the model's rather than an interpolation.

Six tabs: the sliders, the fit with its posterior predictive interval and R_T(t), the
projections under a climate, an importation level and a response you pick, the forecasting
benchmark when one has been run, the thermal curve the model rests on, and a map when the study
carries areal boundaries. Every chart carries a
crosshair readout, and every number in one is also in a table on the page. The command picks up
whatever `scenarios`, `project` and `backtest` left in the output folder, so run it last.

`streamlit run dashboard/app.py` runs the model while you watch. The parameters are continuous
instead of gridded and it can run a projection on demand, at the cost of a Python environment.

[docs/dashboard.md](docs/dashboard.md) covers both.

## Documentation

- [docs/tutorial.md](docs/tutorial.md): the whole tool end to end, with your own data.
- [docs/study-file.md](docs/study-file.md): every field of the study file.
- [docs/model.md](docs/model.md): the equations and where they are implemented.
- [docs/outputs.md](docs/outputs.md): what each output file contains.
- [docs/backtesting.md](docs/backtesting.md): scoring forecasters on a weekly series.
- [docs/dashboard.md](docs/dashboard.md): both dashboards, and how to share them.

## Citing this

If the tool contributed to published work, cite the software version you used; `CITATION.cff` is
what GitHub turns into a formatted citation from the sidebar of the repository. The thermal trait
curves come from Mordecai et al. (2017), *PLoS Neglected Tropical Diseases* 11(4): e0005568, which
should be cited alongside it.

## Licence

MIT. The worked example ships no surveillance data: `examples/synthetic_city/make_data.py`
generates a city, its weather and its thirteen seasons from the parameters written at the top of
that file, so the repository depends on no data licence and the truth behind every number in it
is in the generator.
