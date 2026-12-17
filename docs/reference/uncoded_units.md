# Units With No Code Assigned

Returns the units
[`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md)
left uncoded, paired with their text. Reading them is what shows whether
the corpus carries content the coding frame omits.

## Usage

``` r
uncoded_units(assignments, texts)
```

## Arguments

- assignments:

  Tibble from
  [`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md),
  with `doc_id`, `unit_id`, `start`, `end`, and `code`. Units with
  `status` "error" are excluded.

- texts:

  Character vector of the documents passed to
  [`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md).
  Names become `doc_id`; unnamed vectors are keyed by position.

## Value

A tibble of `doc_id`, `unit_id`, `start`, `end`, and `unit_text`, one
row per uncoded unit, ordered as in `assignments`. Zero rows when every
unit received at least one code.

## See also

[`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md)
to produce assignments.
