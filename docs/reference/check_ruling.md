# Check One Round of Verdicts

Lists what is missing or inconsistent in a round before it is recorded,
in plain sentences. An empty result means the round can be recorded.

## Usage

``` r
check_ruling(ruling, groups, new = NULL, hide = NULL)
```

## Arguments

- ruling:

  Data frame with `group`, `verdict`, and optionally `merge_with` and
  `label`, one row per current group.

- groups:

  Current group label per unit, named by unit identifier, as returned by
  [`replay_rulings()`](https://mshin77.github.io/TextAnalysisR/reference/replay_rulings.md).

- new:

  Optional data frame of new groups with `label`, `definition`, and
  `unit_id`, one row per unit placed in a new group.

- hide:

  Unit identifiers reserved for the holdout.

## Value

A character vector of problems; empty when the round is complete. A
round that keeps every group and adds none settles the refinement, so it
also needs a distinct, non-empty label for every group.

## See also

[`apply_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/apply_ruling.md),
[`ruling_settled()`](https://mshin77.github.io/TextAnalysisR/reference/ruling_settled.md).
