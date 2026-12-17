# Drop Duplicate Articles

Removes near-duplicate articles, which database exports carry whenever
syndicated copy runs in several outlets. Comparison is across the whole
data frame, so this runs after all files are combined; one file at a
time can never reveal a duplicate.

## Usage

``` r
drop_duplicate_articles(
  df,
  text_col = "text",
  date_col = "date",
  threshold = 0.99
)
```

## Arguments

- df:

  Data frame with one row per article.

- text_col:

  Name of the body text column.

- date_col:

  Name of the date column.

- threshold:

  Similarity above which two articles count as duplicates.

## Value

`df` with later copies of each duplicated article removed. Returns `df`
unchanged when it holds fewer than two rows or the comparison fails.

## See also

[`import_news_export()`](https://mshin77.github.io/TextAnalysisR/reference/import_news_export.md),
which calls this when `dedupe = TRUE`
