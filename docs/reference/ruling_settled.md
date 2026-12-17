# Has the Refinement Settled?

The stopping rule for refinement rounds, stated before the rounds begin:
the loop ends on the first round in which every group is kept.

## Usage

``` r
ruling_settled(rulings)
```

## Arguments

- rulings:

  Verdict table with `round` and `verdict`, as stored in a coding
  project.

## Value

`TRUE` when the latest round keeps every group, otherwise `FALSE`.

## See also

[`apply_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/apply_ruling.md).
