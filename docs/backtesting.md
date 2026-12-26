# Scoring forecasters

`arbofit backtest` answers a question the transmission model does not: given this place's weekly
case series, how well can the coming weeks be predicted, and by what. It runs several forecasters
over the same origins, scores them with proper scoring rules, and prints a table.

```bash
arbofit backtest my_study.yaml
```

It needs a weekly series covering several years. One season of reports describes one outbreak,
and a forecaster scored on one outbreak has been scored on one number.

```yaml
data:
  weekly_history:
    path: data/weekly_cases.csv
    date: week_start
    value: cases
```

## What rolling origin means, and why nothing else will do

At each origin week the model is fitted on the rows up to that week and asked for the next 1, 2,
4, 8 and 12. Nothing after the origin is visible to it. The score is therefore what the model
would have achieved had it been running at the time, which is the only number worth anything to
someone deciding whether to use it.

The alternative, fitting on everything and scoring the fit, measures how well a model describes a
season it has already seen. Every model does that well, including models that forecast nothing.

Two details keep the comparison honest, and both are tested:

- **The design row belongs to the origin, not to the target week.** A model that received the
  target week's temperature would be using weather nobody can know a month out. Each forecaster
  is a direct h-step predictor built from the origin's own features.
- **Every model answers at every origin.** A forecaster that cannot be fitted on short history
  falls back to persistence rather than skipping the origin. Skipping would score the models on
  different sets of weeks, usually sparing the weak model the hard ones.

## Reading the table

```
model                       rel WIS      WIS      MAE   cov50   cov95
Seasonal climatology           0.94     1.38     1.46    0.90    0.96
Persistence                    1.00     1.04     1.15    0.89    0.97
Renewal                        1.02     0.81     1.10    0.85    0.91
Random forest on growth        1.03     1.33     1.44    0.27    0.94
Negative-binomial GLM          1.06     1.61     1.88    0.86    0.94
SARIMA                         1.08     1.48     1.42    0.73    0.88
Time-series SIR                1.47     1.68     1.75    0.10    0.14
```

That is the synthetic example: seven models, 47 origins, five horizons, 25 minutes.

**rel WIS** is the number to read: the geometric mean, over every origin and horizon the models
share, of each model's weighted interval score divided by the reference model's. Below one beats
the reference. The geometric mean rather than the arithmetic one, because the weighted interval
score is scale dependent and a case series spans orders of magnitude, so averaging raw scores
lets the largest weeks decide the ranking by themselves.

**WIS** is that score in cases. It rewards a forecast for being both close and narrow, and it
reduces to the absolute error for a point forecast. Its absolute value means nothing across
places; only the comparison within one table does.

**cov50 and cov95** are how often the observation fell inside the stated intervals. A calibrated
model reports about 0.50 and 0.95. A model at 0.99 is not better, it is vague, and the weighted
interval score has already penalised it.

Each model also writes its own file of quantile forecasts next to the scoreboard, with a PIT
value per forecast. A histogram of those values should be flat; a U shape means the intervals are
too narrow and a hump in the middle means they are too wide.

## The forecasters

| Model | What it uses |
|---|---|
| `persistence` | The last count, with a spread from recent changes. The one to beat. |
| `climatology` | Counts seen in the same week of year in earlier seasons. Knows only the calendar. |
| `sarima` | Seasonal ARIMA on log counts. |
| `glm_nb` | Negative-binomial regression on lags, harmonics and lagged thermal suitability. |
| `tsir` | Time-series SIR, with susceptibles reconstructed from cumulative cases. |
| `renewal` | A renewal equation with a seasonal reproduction-number profile. |
| `rf_growth` | A random forest on weekly log growth, simulated forward with its own error model. |

They need nothing heavier than scikit-learn and statsmodels. The gradient-boosting and
deep-learning forecasters that appear in published benchmarks are deliberately absent: they would
add hundreds of megabytes of dependencies to a tool whose main job is the transmission model.

Beating persistence at one week ahead is hard and beating it at eight is the point. A model that
wins at every horizon on a quiet series is usually a model that has learned to predict zero.

## Recalibrating the intervals

```bash
arbofit backtest my_study.yaml --conformal
```

Every model appears twice, the second with `+cp`. A conformalised forecast keeps the model's
median and rebuilds the interval around it from the errors that model has already made at that
horizon, which is a distribution-free guarantee: if the past errors are exchangeable with the
next one, the stated coverage is the coverage you get.

Two things to know before reading it. The correction needs a calibration set, and the one it
starts from is small: `arbofit.forecasting.conformal.min_calibration_for(0.05)` returns 39, which
is how many past errors a 95% band needs before its quantile is interior rather than the largest
error on record. Below that the band is too narrow whatever the level says. And exchangeability
is exactly what an outbreak breaks: errors made in a quiet year do not describe the errors a
model will make when transmission takes off.

## Cost, and how to get a first look

The cost is origins times horizons times models. The defaults start after 104 weeks of burn-in
and step 4 weeks, which on a decade of data is about a hundred origins: a few minutes for the
baselines, longer for the random forest and SARIMA.

```bash
arbofit backtest my_study.yaml --models persistence,climatology,glm_nb --horizons 1,4 --step 12
```

Results are cached per model, so adding a model later costs only that model, and interrupting
costs nothing. `--overwrite` recomputes.

## Coverage is not a footnote

The two coverage columns catch failures the score alone hides. A model can rank well and still be
useless to a decision if its intervals are wrong, and on the synthetic example two of the seven
are:

The time-series SIR states 95% intervals that hold 14 per cent of the observations, and the
random forest states 50% intervals that hold 27 per cent.

Nothing is broken in either. The SIR takes its spread from the residual scatter of a regression
on log counts, and where most weeks are zero that scatter is far too small; it is a model for an
endemic setting, run here on a place that has an outbreak once in thirteen years. The benchmark
says so, which is what it is for.

Read the coverage columns before the ranking. A model with the best score and 14 per cent
coverage is a model that will be confidently wrong at the moment it matters.

## When the answer is that nobody can forecast it

On a place that is quiet most years, the benchmark is dominated by weeks where the right answer
is zero, every model gets them right, and the table is a tight cluster around one. The synthetic
example lands there: seasonal climatology at 0.94 and everything else between 1.00 and 1.05
against persistence.

That is a real finding and worth reporting as one. It says the series carries little
week-to-week signal, and that a decision should rest on the seasonal window and the transmission
model rather than on a weekly forecast. It is also the reason the benchmark exists: without it,
any of these models could have been deployed on the strength of a plot of its in-sample fit.

One row is worth a second look. The renewal projection has the lowest absolute WIS of all seven,
0.81 against persistence's 1.04, yet its relative score is 1.02. It wins the large weeks, where
absolute scores are made, and loses a little on the many quiet ones, which the geometric mean of
ratios weights equally. Which of the two numbers matters depends on whether the question is
about the whole year or only about the weeks when something is happening.
