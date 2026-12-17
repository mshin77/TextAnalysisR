# Identify Topic Trends

Compares the share of documents of linked topics in consecutive periods.
Topics fitted separately in each period have arbitrary numbers, so
topics are first linked by the cosine similarity of their embedding
centroids
([`link_period_topics()`](https://mshin77.github.io/TextAnalysisR/reference/link_period_topics.md));
each link then shows whether the later topic holds a larger or smaller
share of its period's documents than the earlier one.

## Usage

``` r
identify_topic_trends(temporal_results, min_similarity = 0.8, ...)
```

## Arguments

- temporal_results:

  The temporal_results element of
  [`fit_temporal_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_temporal_model.md).

- min_similarity:

  Smallest cosine similarity that links two topics (default: 0.8).

- ...:

  Additional parameters (currently unused).

## Value

A tibble with one row per link: periods, topics, keywords, similarity,
the share of each period's documents in each topic, and share_change
(later share minus earlier share).
