# Assign New Documents to a Fitted Topic Model

Assigns topics to new texts with a fitted BERTopic model.

## Usage

``` r
transform_topic_model(fit, texts, embeddings = NULL)
```

## Arguments

- fit:

  Result of
  [`fit_embedding_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_embedding_model.md)
  or
  [`load_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/load_topic_model.md).

- texts:

  Character vector of new documents.

- embeddings:

  Optional embedding matrix with one row per element of `texts`.
  Required when `fit` was built from API embeddings (OpenAI, Gemini),
  which the stored model cannot recompute.

## Value

A data frame with `text` and `topic`.

## Details

Topic IDs follow
[`fit_embedding_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_embedding_model.md):
1-based, with 0 for outliers. Outlier reduction applied at fit time is
not repeated, so new documents can be assigned 0 even when the training
documents have none. Blank and missing texts get `NA`.

## See also

[`save_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/save_topic_model.md),
[`load_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/load_topic_model.md).
