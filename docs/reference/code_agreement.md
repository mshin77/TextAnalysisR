# Inter-Coder Agreement From Code Assignments

Chance-corrected agreement between two or more coders' code assignments.
Reports Krippendorff's alpha and Cohen's/Fleiss' kappa (via irr) plus
percent agreement, Gwet's AC1, and PABAK computed inline. AC1 and PABAK
stay stable under skewed code prevalence, where kappa collapses (the
kappa paradox).

## Usage

``` r
code_agreement(
  assignments,
  metrics = c("alpha", "kappa", "ac1", "pabak", "percent"),
  units = c("intersection", "union"),
  by_code = TRUE,
  align = c("grid", "presence", "coverage"),
  codebook_authors = NULL,
  codebook = NULL
)
```

## Arguments

- assignments:

  Data frame with `doc_id`, `code`, and `coder` columns. `unit_id` and
  `confidence` are used when present. Coverage additionally requires
  `start` and `end`.

- metrics:

  Metrics to report: any of "alpha", "kappa", "ac1", "pabak", "percent"
  (all by default). Grid alignment only. `pabak` is defined for two
  coders and returns `NA` for more.

- units:

  "intersection" (default, units coded by every coder) or "union"
  (uncoded units count as missing). Grid alignment only.

- by_code:

  Logical; also report per-code agreement.

- align:

  "grid" (default) when coders give one code per unit, "presence" when a
  unit may carry several codes, "coverage" when each marked its own
  spans. Grid keeps the highest-confidence code where a coder gave
  several and warns that agreement on the remaining codes is lost.
  Presence scores every code as present or absent on each unit a coder
  reviewed, reports per-code statistics in `by_code`, their mean in
  `overall`, and `set_match`, the share of shared units on which coders
  gave the identical set of codes. Coverage reports span overlap and
  ignores `metrics`/`units`. Under grid and presence, a row with `code`
  `NA` records a unit the coder reviewed and left uncoded, which counts
  as a rating ("(none)" under grid, absent under presence). Rows with
  `status` "error" (a failed AI call) are dropped: they record no
  judgment.

- codebook_authors:

  Character vector of `coder` values that wrote or revised the codebook.
  When supplied, metrics are also computed among the remaining coders
  alone. Agreement with a coder who shaped the coding frame reflects
  that shared calibration, so the two figures answer different
  questions. Applies to grid and presence; ignored when
  `align = "coverage"`.

- codebook:

  Optional codebook: a data frame with a `code` column, or a character
  vector of codes. Under grid alignment, PABAK and AC1 then take the
  number of categories q from the codebook codes together with any other
  observed category such as "(none)". Without it, q is the number of
  categories observed in the ratings. Presence and per-code statistics
  are binary (q = 2) either way.

## Value

A list with `overall`, `by_code` (NULL when `by_code` is FALSE),
`disagree`, and `independent` (NULL unless `codebook_authors` is
supplied and at least two other coders remain). Presence alignment adds
`codes_left_out`, the number of codes never applied on a shared unit;
these are excluded from `by_code` and the `overall` means, since a code
absent from every shared unit would otherwise score perfect agreement.
For grid alignment these are the metric, per-code, and disagreement
tables; for coverage they hold per-coder-pair span coverage and the
uncovered spans. In the metric tables `n` counts the units each
statistic was computed on: units carrying a code from every coder for
`percent`, `pabak`, and `kappa`; units carrying a code from at least two
for `ac1` and `alpha`. `n` is `NA` wherever the estimate is.

## See also

[`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md)
to produce assignments;
[`merge_codes()`](https://mshin77.github.io/TextAnalysisR/reference/merge_codes.md)
to combine coders;
[`code_retest()`](https://mshin77.github.io/TextAnalysisR/reference/code_retest.md)
for AI stability.
