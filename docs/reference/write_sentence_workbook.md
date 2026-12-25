# Write Topics and Their Sentences to Excel

Saves a workbook for reading and comparing topics before merging them.
The first sheet has one row per topic with its top words and closest
topics; the second has one row per text, closest to its topic's center
first. Both carry the merged topic and final label, so each text can be
followed to its theme. Topics merged into another topic are shaded.

## Usage

``` r
write_sentence_workbook(
  texts,
  topics,
  vectors,
  file,
  merged = character(0),
  labels = character(0),
  sources = NULL,
  source_name = "Document",
  unit = "Sentence",
  stop_words = quanteda::stopwords("en")
)
```

## Arguments

- texts:

  Named character vector of texts; names are unit IDs.

- topics:

  Topic of each text before merging, `NA` for texts in no topic.

- vectors:

  Numeric matrix, one row per text: embeddings or `theta`.

- file:

  Path of the `.xlsx` file to write.

- merged:

  Optional named character vector giving the merged topic of each topic.
  Empty (default) leaves the column blank.

- labels:

  Optional named character vector giving the final label of each merged
  topic.

- sources:

  Optional document or item ID of each text.

- source_name:

  Column name for `sources` (default `"Document"`).

- unit:

  Name of one text (default `"Sentence"`), used for the second sheet and
  its columns.

- stop_words:

  Words to leave out of the top words, as in
  [`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md).

## Value

The file path, invisibly.

## See also

[`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md),
[`plot_topic_hierarchy()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_hierarchy.md),
[`write_label_workbook()`](https://mshin77.github.io/TextAnalysisR/reference/write_label_workbook.md)
