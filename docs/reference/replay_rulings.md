# Replay Every Recorded Round

Rebuilds the current grouping from the detected grouping and every round
of verdicts, in round order. Units placed in a new group during a round
move to it after that round's verdicts apply.

## Usage

``` r
replay_rulings(
  groups,
  rulings,
  embeddings = NULL,
  new_units = NULL,
  min_size = 10,
  max_parts = 4,
  seed = 2026
)
```

## Arguments

- groups:

  Detected group label per unit, named by unit identifier. `NA` marks
  units no group holds.

- rulings:

  Verdict table with `round`, `group`, `verdict`, and `merge_with`, as
  stored in a coding project. Rows with verdict "new" record new groups
  and are skipped here.

- embeddings:

  Numeric matrix, one row per unit; needed for splits.

- new_units:

  Optional table with `round`, `group`, and `unit_id`: the units placed
  in each new group.

- min_size, max_parts, seed:

  Passed to
  [`apply_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/apply_ruling.md).

## Value

A character vector of current group labels, named by unit identifier.

## See also

[`apply_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/apply_ruling.md),
[`check_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/check_ruling.md).
