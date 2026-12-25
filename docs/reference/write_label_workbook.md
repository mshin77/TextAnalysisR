# Write the Topic Label Table to Excel

Saves a
[`topic_label_table()`](https://mshin77.github.io/TextAnalysisR/reference/topic_label_table.md)
as a one-sheet Excel workbook with the same columns. Coder 1 leaves
`custom_label` empty to keep the LLM label or types a revised one (paste
another topic's label to merge topics, or type a new name). Coder 2
picks "agree" or "revise" in `coder2_check` from a dropdown and, for
"revise", writes the suggested label and reason in `coder2_note`.

## Usage

``` r
write_label_workbook(labels_tab, file)
```

## Arguments

- labels_tab:

  A table from
  [`topic_label_table()`](https://mshin77.github.io/TextAnalysisR/reference/topic_label_table.md).

- file:

  Path of the `.xlsx` file to write.

## Value

The file path, invisibly.

## See also

[`topic_label_table()`](https://mshin77.github.io/TextAnalysisR/reference/topic_label_table.md)
