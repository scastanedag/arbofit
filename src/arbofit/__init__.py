"""Fit a temperature-driven arbovirus transmission model to local case reports.

The package is organised by the kind of reasoning each part does:

``study``        a study read from a YAML file: where the data are, how long the season is, who
                 lives there. Everything specific to a place is here and nowhere else.
``mechanistic``  the thermal biology of *Aedes aegypti*, the SEIR-SEI transmission model, its
                 analytic reproduction number, Bayesian calibration, the stochastic version used
                 for projections, and the multi-season hierarchical fit.
``nowcast``      the onset-to-report delay, estimated from a reporting triangle.
``projections``  what the seasons ahead could bring, over the posterior.
``dashboard``    the grid of model runs behind the interactive page.
``cli``          the ``arbofit`` command.

The mosquito biology comes from published laboratory thermal trait curves rather than from the
case data, which is what lets the same model be fitted in a place it was never built for.
"""

__version__ = "1.0.0"
