# Link Topics Across Periods

Links topics fitted separately in each period (from
[`fit_temporal_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_temporal_model.md))
by the cosine similarity of their centroids in the embedding space, for
consecutive periods. Because each period has its own topics, a topic can
continue, split into several later topics, merge with others, appear, or
fade. This is the embedding counterpart of co-word thematic evolution.

## Usage

``` r
link_period_topics(
  temporal_results,
  min_similarity = 0.8,
  n_keywords = 3,
  outlier_topics = c(-1, 0)
)
```

## Arguments

- temporal_results:

  The temporal_results element of
  [`fit_temporal_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_temporal_model.md):
  one list per period with embeddings, topic_assignments and
  topic_keywords.

- min_similarity:

  Smallest cosine similarity drawn as a link (default: 0.8).

- n_keywords:

  Number of keywords kept in each topic name (default: 3).

- outlier_topics:

  Topic ids to leave out (default: -1 and 0).

## Value

A list with nodes (period, topic, documents, name) and links (from and
to node rows, similarity).
