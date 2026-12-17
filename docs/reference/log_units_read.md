# Record Units Read During Refinement

Appends the units a researcher opened, so the report can state how much
of the corpus refinement read and the holdout can exclude every unit
seen.

## Usage

``` r
log_units_read(units_read = NULL, unit_ids, round, step, coder)
```

## Arguments

- units_read:

  Existing table, or `NULL` to start one.

- unit_ids:

  Units opened.

- round:

  Refinement round.

- step:

  Where they were read, e.g. "ruling" or "annotate".

- coder:

  Coder name.

## Value

The table with new rows appended; units already recorded for the same
round, step, and coder are not repeated.

## See also

[`draw_holdout()`](https://mshin77.github.io/TextAnalysisR/reference/draw_holdout.md).
