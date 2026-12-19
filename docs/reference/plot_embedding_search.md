# Plot Embedding Topic Search

Plots topics against seed ARI for each setting from
[`search_embedding_topics()`](https://mshin77.github.io/TextAnalysisR/reference/search_embedding_topics.md).
Point size is the outlier share; the chosen setting is circled.

## Usage

``` r
plot_embedding_search(search_result)
```

## Arguments

- search_result:

  The list returned by
  [`search_embedding_topics()`](https://mshin77.github.io/TextAnalysisR/reference/search_embedding_topics.md).

## Value

A ggplot object.
