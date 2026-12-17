# Import a News-Database Export

Parses a LexisNexis-style export with `LexisNexisTools`, returning one
row per article with the body text separated from the headline, outlet,
date, section, and author. Headline and outlet stay as their own fields
rather than entering the body, so they can group or filter documents
without inflating word counts.

## Usage

``` r
import_news_export(file_paths, dedupe = FALSE, threshold = 0.99)
```

## Arguments

- file_paths:

  Character vector of export file paths (docx, txt, or pdf).

- dedupe:

  Logical; drop near-duplicate articles, which database exports carry
  when syndicated copy runs in several outlets.

- threshold:

  Similarity above which two articles count as duplicates.

## Value

A data frame with `text`, `category`, `headline`, `newspaper`, `date`,
`section`, and `author`, or NULL when nothing parses as an export.

## See also

[`import_files()`](https://mshin77.github.io/TextAnalysisR/reference/import_files.md)
for ordinary documents;
[`remove_metadata_lines()`](https://mshin77.github.io/TextAnalysisR/reference/remove_metadata_lines.md)
for exports this cannot parse
