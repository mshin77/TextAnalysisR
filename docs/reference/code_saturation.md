# Code Saturation Curve

Counts distinct codes after each unit is coded, in coding order. A curve
with no new code in the last `window` units is evidence the codebook
stopped learning; a rising curve means new codes still appear. This is
code saturation; it does not show meaning saturation, when each code's
dimensions are fully understood.

## Usage

``` r
code_saturation(assignments, window = 10)
```

## Arguments

- assignments:

  Table with `unit_id`, `code`, `status`, and `timestamp`, such as
  `project$assignments`. Rows with status "human", "human-none", or
  "ai-confirmed" count; "human-none" adds a unit and no code.

- window:

  Units without a new code that mark the curve saturated (default 10).

## Value

A list with `curve` (`step`, `unit_id`, `new_codes`, `distinct_codes`)
and `summary` (`n_units`, `n_codes`, `last_new_step`, `units_since_new`,
`window`, `saturated`).

## See also

[`round_summary()`](https://mshin77.github.io/TextAnalysisR/reference/round_summary.md)
for the uncoded share across rounds.
