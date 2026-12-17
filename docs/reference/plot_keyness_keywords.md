# Plot Statistical Keyness

Creates a horizontal bar plot of distinctive keywords by keyness score.

## Usage

``` r
plot_keyness_keywords(
  keyness_data,
  title = NULL,
  group_label = NULL,
  measure = NULL
)
```

## Arguments

- keyness_data:

  Data frame from extract_keywords_keyness()

- title:

  Plot title (default: "Top Keywords by Keyness" followed by the
  measure, e.g. "(G-squared)")

- group_label:

  Optional label for the target group (default: NULL)

- measure:

  Keyness measure behind `Keyness_Score`: "lr", "chi2", "exact", or
  "pmi". `NULL` (default) reads `attr(keyness_data, "measure")` and
  falls back to "lr". Sets the axis, hover, and title labels.

## Value

A plotly bar chart
