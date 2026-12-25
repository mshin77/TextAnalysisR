# Plot the Topic Hierarchy

Draws topics as a tree that joins topics using similar words (Ward
linkage on the cosine distance between c-TF-IDF word scores). The tree
suggests which topics to read side by side; it does not show that two
topics mean the same thing. Hover a point for the topic's size, top
words and closest topics.

## Usage

``` r
plot_topic_hierarchy(
  word_scores,
  labels = NULL,
  sizes = NULL,
  level = "topics",
  unit = "sentences",
  title = "Topic Hierarchy by Word Similarity"
)
```

## Arguments

- word_scores:

  Matrix from
  [`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md),
  at least two topics.

- labels:

  Optional named character vector of topic labels. The default is the
  topic and its first three words.

- sizes:

  Optional named vector with the number of texts in each topic.

- level:

  What the tree shows, `"topics"` (default) or `"themes"`.

- unit:

  Name of the texts in the tooltip (default `"sentences"`).

- title:

  Plot title.

## Value

A plotly object.

## See also

[`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md),
[`write_sentence_workbook()`](https://mshin77.github.io/TextAnalysisR/reference/write_sentence_workbook.md)
