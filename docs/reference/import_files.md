# Process Files

This function processes different types of files and text input based on
the dataset choice.

## Usage

``` r
import_files(
  dataset_choice,
  file_info = NULL,
  text_input = NULL,
  pdf_unit = c("line", "page", "document")
)
```

## Arguments

- dataset_choice:

  A character string indicating the dataset choice.

- file_info:

  A data frame containing file information with a column named
  'filepath' (default: NULL).

- text_input:

  A character string containing text input (default: NULL).

- pdf_unit:

  How a PDF becomes rows: "line" (default, one row per text line),
  "page" (one row per page), or "document" (one row per file).

## Value

A data frame containing the processed data. PDF rows carry `page` and
`page_end`, the first and last PDF page of the row's text, so a coded
quote stays traceable to its source page. Other formats have no page
columns; combined with PDFs, their rows get `NA`. When several files are
imported, each row carries a `file` column with the source file name
(`file_info$name` when present, otherwise the base name of `filepath`),
unless the file already has a `file` column. Two-column PDF pages are
split at the column gutter and read left column first.

## Examples

``` r
if (interactive()) {
  mydata <- TextAnalysisR::SpecialEduTech
  mydata <- TextAnalysisR::import_files(dataset_choice = "Upload an Example Dataset")
  head(mydata)

  xlsx_path <- system.file("extdata", "SpecialEduTech.xlsx",
                           package = "TextAnalysisR")
  file_info <- data.frame(filepath = xlsx_path)
  mydata <- TextAnalysisR::import_files(dataset_choice = "Upload Your File",
                                          file_info = file_info)
  head(mydata)


  text_input <- paste("Virtual manipulatives for algebra instruction",
                      "manipulatives mathematics learning disability",
                      "This study examined virtual manipulatives effects on",
                      "students with learning disabilities")
  mydata <- TextAnalysisR::import_files(dataset_choice = "Copy and Paste Text",
                                          text_input = text_input)
  head(mydata)
}
```
