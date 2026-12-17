# Read a Qualitative Coding Project

Reads a project saved by
[`save_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/save_coding_project.md).
Tables and columns added in later versions are filled in empty, so older
files open without loss. Rows written before stage tags existed get
their `stage` from what they are: verdicts and rounds are "refine",
holdout units are "confirm", other codes and unit memos are "annotate",
and category memos are "refine".

## Usage

``` r
read_coding_project(path)
```

## Arguments

- path:

  Path to the `.rds` file.

## Value

A list of class `coding_project`.

## See also

[`save_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/save_coding_project.md).
