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

Every chart answers to the pointer. Moving across one brings up a crosshair and a readout
listing each line's value at that date or week, so a number can be taken off the page without
reading it against an axis. Nothing lives only in a tooltip: every value in one is also in a
table or a direct label on the page.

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

### The tabs

*What if* is the sliders and the curve they produce, against the season as fitted.

*The season as it was* is the fit itself: every report against what the model expected, with the
95 per cent posterior predictive interval, and R_T(t) below it with the date it crossed one
marked. Four headline numbers sit above them: the peak reproduction number, that crossing date
with its interval, the infections behind the reported cases, and the attack rate. A model that
misses the observed points here cannot be trusted on the other tabs, which is why this panel
exists.

*The seasons ahead* shows the projections, when `arbofit project` has been run. Three selectors
sit above it, for the climate, the importation level and the response, and the probabilities
below them change as you choose: this is the panel for asking what an earlier response is worth
before deciding to fund one. Under them, the window of vulnerability gives the weeks of the year
in which one infected traveller can start something.

*Can it be forecast?* holds the rolling-origin benchmark, when `arbofit backtest` has been run:
the scoreboard with coverage beside every score, and skill against the forecast horizon. Six
models are drawn and labelled, the rest go in as grey context and stay in the table, because a
seventh hue is not a colour anybody can tell from the first six. A checkbox brings in the
conformal copies. It is the tab that answers whether a weekly forecast is worth having here at
all.

*Temperature* is the thermal curve the whole model rests on, with the range this season actually
spent marked on it. It is the panel to show someone who asks why a model would care about
temperature at all.

### Colour

The series colours are the Okabe-Ito hues, stepped twice: one column for the light surface and a
darker column for the dark one. Both were checked for the lightness band, the chroma floor,
separation under deuteranopia, protanopia and tritanopia, and contrast against their own
background. Dark mode is a second palette rather than an inversion, because three of the light
steps are too light to hold against a dark background.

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

## The map

A study with areal boundaries gets a sixth tab. `arbofit.dashboard.geography` turns rings of
longitude and latitude into SVG paths and takes any number of value layers, which the viewer
switches between:

```python
from arbofit import dashboard as dash

payload["geography"] = dash.geography(
    features={"north": [[(lon, lat), ...]], "south": [[...]]},  # rings per unit
    layers=[
        {
            "id": "incidence",
            "label": "Cases per 100 000",
            "values": {"north": 12.4, "south": 0.0},
            "unit": "per 100 000",
            "scale": "symlog",
        },
        {"id": "season", "label": "Days above half-maximum suitability", "values": {"north": 180, "south": 145}},
    ],
    names={"north": "North district", "south": "South district"},
    outline={"keys": ["north"], "label": "most likely cluster"},
    facts={"north": {"residents": "48,000"}},
)
```

Three things are decided for you because getting them wrong is the usual way a choropleth
misleads. The rings are projected to an equal-area conic before they become paths, so two units
that cover the same ground cover the same pixels; a map drawn in raw degrees shrinks the
northern ones and the eye weighs them accordingly. Magnitude gets one hue from light to dark,
never a rainbow, with a separate ramp for dark mode so the page does not turn into a lamp. And a
unit with no value keeps its boundary in the missing colour rather than disappearing, because a
hole in a map reads as absent data and not as a zero.

Everything under the pointer is also in a table below the map, so no number lives only in a
hover.
