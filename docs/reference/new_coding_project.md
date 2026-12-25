# Start a Qualitative Coding Project

Creates the project record one coder works in: the codebook, code
assignments, memos, positionality, the refinement rounds and the verdict
on every group, the units read during refinement, the holdout drawn for
confirmation, the topic labels, and the settings of each AI coding run
([`code_provenance()`](https://mshin77.github.io/TextAnalysisR/reference/code_provenance.md)).
One coder per project;
[`merge_codes()`](https://mshin77.github.io/TextAnalysisR/reference/merge_codes.md)
combines coders.

## Usage

``` r
new_coding_project(coder, context = NA_character_)
```

## Arguments

- coder:

  Coder name, recorded on every assignment and verdict.

- context:

  Free-text note on the sample and setting. Optional.

## Value

A list of class `coding_project`.

## See also

[`save_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/save_coding_project.md),
[`read_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/read_coding_project.md).
