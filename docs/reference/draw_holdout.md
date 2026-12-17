# Draw a Blind Holdout From Units Never Read

Draws the confirmation sample only from units no one opened during
refinement, so confirmation tests the codebook on units it was not built
from.

## Usage

``` r
draw_holdout(
  unit_ids,
  units_read = NULL,
  n = 50,
  strata = NULL,
  seed = 2026,
  clusters = NULL
)
```

## Arguments

- unit_ids:

  All unit identifiers.

- units_read:

  Table from
  [`log_units_read()`](https://mshin77.github.io/TextAnalysisR/reference/log_units_read.md),
  or a character vector of unit identifiers to exclude.

- n:

  Sample size.

- strata:

  Optional grouping, one value per `unit_ids` (e.g. survey question).
  Sizes follow each stratum's share of the available units, rounded by
  largest remainder. Missing values form their own stratum.

- seed:

  Seed for the draw.

- clusters:

  Optional grouping, one value per `unit_ids` (e.g. participant). Whole
  clusters are held out, so no unit in the holdout shares a cluster with
  a unit left in. Clusters are drawn until the holdout is as close to
  `n` units as whole clusters allow. A cluster with any unit read is not
  eligible. Cannot be combined with `strata`.

## Value

A character vector of unit identifiers. When fewer than `n` units
remain, all of them are returned with a warning.

## See also

[`log_units_read()`](https://mshin77.github.io/TextAnalysisR/reference/log_units_read.md),
[`code_agreement()`](https://mshin77.github.io/TextAnalysisR/reference/code_agreement.md).
