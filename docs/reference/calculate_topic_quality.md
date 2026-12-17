# Calculate Semantic Topic Quality Metrics

Internal function to calculate quality metrics for semantic topic
modeling results. Outlier topic 0 is excluded from coherence,
separation, and size metrics and counted in `n_outliers`.
`overall_quality` is the mean of coherence and bounded separation \\s /
(1 + s)\\, so it rises with both.

## Usage

``` r
calculate_topic_quality(
  embeddings,
  topic_assignments,
  similarity_matrix = NULL
)
```

## Arguments

- embeddings:

  Document embeddings matrix.

- topic_assignments:

  Vector of topic assignments.

- similarity_matrix:

  Optional similarity matrix.

## Value

A list of quality metrics.
