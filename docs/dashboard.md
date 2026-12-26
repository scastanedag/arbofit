# The dashboards

Two ways to put the model in front of someone who has to decide something. One is a file you can
email; the other runs the model live.

## The HTML page

```bash
arbofit dashboard my_study.yaml
```

This runs the model 2025 times, once for every combination of four sliders, and writes a single
HTML file with all of it inside. Open the file in any browser. It fetches nothing, so it works on
a laptop with no connection, on a locked-down hospital machine, and inside an email attachment.
Nothing it does leaves the machine it opens on, which matters when the underlying case data are
not public.

It takes under a minute to build and lands at about half a megabyte.

### The four sliders

**Transmission potential** multiplies the fitted R_T,max, from half to twice. This is the
sensitivity analysis a reviewer asks for: how much of the conclusion survives if the fit were
substantially wrong.

**Response timing** moves the control midpoint from four weeks earlier to four weeks later. On
most seasons this is the slider that moves the total furthest, because an epidemic growing
exponentially is cheapest to stop early.

**Response strength** scales the fitted intensity, from no control at all to applying it twice
over. Intensity is a fraction of the mosquito population removed, so it cannot be doubled by
multiplication: what survives control is 1 - theta, and doing it twice over leaves
(1 - theta) squared, which is how the slider works.

**Temperature** shifts the whole season between one degree cooler and three warmer. The shape of
the response is fixed by the laboratory curves, so a warmer season does not simply mean a larger
one: past the optimum, warming reduces transmission.

### The five tabs

*What if* is the sliders and the curve they produce, against the season as fitted.

*The season as it was* is the fit itself: every report against what the model expected, with the
95 per cent posterior predictive interval, and R_T(t) below it. A model that misses the observed
points here cannot be trusted on the other tabs, which is why this panel exists.

*The seasons ahead* shows the projections, when `arbofit project` has been run. The window of
vulnerability is the one to look at first: the weeks of the year in which one infected traveller
can start something.

*Can it be forecast?* holds the rolling-origin benchmark, when `arbofit backtest` has been run:
the scoreboard with coverage beside every score, and skill against the forecast horizon. It is
the tab that answers whether a weekly forecast is worth having here at all.

*Temperature* is the thermal curve the whole model rests on, with the range this season actually
spent marked on it. It is the panel to show someone who asks why a model would care about
temperature at all.

### What the page cannot say

Every cell of the grid is the model run at the posterior median, so the sliders carry no credible
intervals. They show what the fitted model implies, which is a sensitivity analysis. The
uncertainty is on the other tabs: the fitted panel has the posterior predictive interval, the
counterfactual table has an interval per row, and the projections run over the whole posterior.

Combinations far from the fit should be read as directions rather than predictions. Nothing
constrains the model at twice the fitted transmission potential, and the page says so when the
season you have built is more than three times the one that happened.

### Sharing it

The file is self-contained, so sharing it means sending the file. Two things to know first. The
page contains the case series it was built from, so it is as confidential as that series. And the
state of the sliders is written into the address, after the `#`, so a particular setting can be
sent as a link to the same file.

## The live app

```bash
pip install "arbofit[dashboard]"
streamlit run dashboard/app.py -- --study examples/synthetic_city/synthetic_city.yaml
```

This runs the model while you watch. Every slider move integrates the equations again, so the
parameters are continuous rather than gridded, the susceptible fraction becomes a slider too, and
a projection can be run on demand. It needs a Python environment, which is the trade.

Use it for exploring and for a room with a projector. Use the HTML page for anything you have to
send to someone else.

## Building a dashboard for a meeting

The order that works:

```bash
arbofit fit       my_study.yaml      # once, slow
arbofit summarise my_study.yaml
arbofit scenarios my_study.yaml      # gives the dashboard its counterfactual table
arbofit project   my_study.yaml --draws 200 --workers 4
arbofit backtest  my_study.yaml      # only if the study has a weekly history
arbofit dashboard my_study.yaml      # picks up everything written above
```

The dashboard command reads whatever the earlier commands left in `output_dir` and folds it in.
Run it last, and run it again after anything changes.
