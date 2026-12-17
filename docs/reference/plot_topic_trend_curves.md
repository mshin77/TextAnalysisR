# Plot Topic Trend Curves

Draws each topic's fitted share over time with its uncertainty band and
the observed shares, one panel per topic. Periods in which a topic grew
or declined are shaded, so the timing of change is visible at a glance.
The fitted values can come from any model (for example a Bayesian smooth
per topic or a generalized additive model).

## Usage

``` r
plot_topic_trend_curves(
  shares,
  change_periods = data.frame(topic = character(), start = numeric(), end = numeric(),
    direction = character()),
  ncol = 3
)
```

## Arguments

- shares:

  Data frame with columns topic, year, fitted, low, high and share (the
  observed share, drawn as points).

- change_periods:

  Data frame with columns topic, start, end and direction ("Increasing",
  "Decreasing" or "Stable"), one row per period (default: no periods
  shaded).

- ncol:

  Number of panel columns (default: 3).

## Value

A ggplot object.
