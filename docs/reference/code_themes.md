# Themes From Coded Units

Groups codes under the themes named in the codebook and counts the coded
units and documents each theme covers. Codes without a theme fall under
"(no theme)". Themes are the researcher's grouping; nothing is inferred.

## Usage

``` r
code_themes(assignments, codebook)
```

## Arguments

- assignments:

  Table with `unit_id`, `doc_id`, `code`, and `status`, such as
  `project$assignments`. Rows with status "human" or "ai-confirmed"
  count.

- codebook:

  Table with `code` and `theme`, such as `project$codebook`.

## Value

A tibble with `theme`, `codes`, `n_codes`, `n_units`, and `n_docs`.

## See also

[`code_saturation()`](https://mshin77.github.io/TextAnalysisR/reference/code_saturation.md)
for the code accumulation curve.
