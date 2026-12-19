# Code Co-occurrence

Counts, for each pair of codes, the units that carry both. The
c-coefficient is the overlap of the two codes' units, from 0 (never
together) to 1 (always together).

## Usage

``` r
code_cooccurrence(assignments)
```

## Arguments

- assignments:

  Table with `unit_id`, `code`, and `status`, such as
  `project$assignments`. Rows with status "human" or "ai-confirmed"
  count.

## Value

A tibble with `code_a`, `code_b`, `n_both` (units with both codes),
`n_a`, `n_b` (units with each code), and `c_coefficient`
(`n_both / (n_a + n_b - n_both)`), sorted by `n_both`.

## See also

[`code_themes()`](https://mshin77.github.io/TextAnalysisR/reference/code_themes.md)
for units per theme,
[`code_saturation()`](https://mshin77.github.io/TextAnalysisR/reference/code_saturation.md)
for the code accumulation curve.
