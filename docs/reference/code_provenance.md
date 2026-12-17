# Coding Run Provenance

Returns the settings recorded by
[`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md)
as a one-row tibble: provider, model, temperature, prompt and codebook
hashes, unit, package version, and run time. Pass a model id with a
dated snapshot (for example "gpt-4o-2024-08-06") to
[`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md)
so the run can be repeated.

## Usage

``` r
code_provenance(x)
```

## Arguments

- x:

  Output of
  [`apply_codes()`](https://mshin77.github.io/TextAnalysisR/reference/apply_codes.md).

## Value

A one-row tibble.
