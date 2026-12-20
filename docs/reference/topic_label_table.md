# Topic Label Table for Coders

Builds one row per topic for coders to label: the LLM label, a
`custom_label` column prefilled with it, Coder 2 columns, counts, top
words, and the sentences closest to the topic's center. Works for
embedding topic models (pass embeddings and the HDBSCAN core) and for
STM (pass the document-topic proportions `theta`).

## Usage

``` r
topic_label_table(
  texts,
  topics,
  vectors,
  core = !is.na(topics),
  labels = NULL,
  top_words = NULL,
  participants = NULL,
  n_examples = 10
)
```

## Arguments

- texts:

  Named character vector of texts; names are unit IDs.

- topics:

  Topic of each text, `NA` for texts in no topic.

- vectors:

  Numeric matrix, one row per text: embeddings or `theta`.

- core:

  Logical, texts used for topic centers and representative sentences.
  Defaults to every text with a topic; pass the clustered (not
  reassigned) texts for an embedding model.

- labels:

  Optional data frame from
  [`suggest_group_labels()`](https://mshin77.github.io/TextAnalysisR/reference/suggest_group_labels.md)
  with `group`, `label` and `definition`.

- top_words:

  Optional named character vector of top words, one string per topic.

- participants:

  Optional participant or document ID of each text.

- n_examples:

  Representative texts per topic, closest to its center (default 10).
  Texts can be sentences, responses, documents or dialogue turns.

## Value

A tibble, one row per topic, largest first, with `topic`, `llm_label`,
`custom_label`, `coder2_check`, `coder2_note`, `llm_definition`, counts,
`top_words`, and `similarity_k`/`sentence_k` pairs.

## See also

[`write_label_workbook()`](https://mshin77.github.io/TextAnalysisR/reference/write_label_workbook.md),
[`suggest_group_labels()`](https://mshin77.github.io/TextAnalysisR/reference/suggest_group_labels.md),
[`validate_categories()`](https://mshin77.github.io/TextAnalysisR/reference/validate_categories.md)
