# Plot Topic Evolution

Draws the links from
[`link_period_topics()`](https://mshin77.github.io/TextAnalysisR/reference/link_period_topics.md)
as a Sankey diagram with one column per period, in the style of co-word
thematic evolution maps. Link width is the cosine similarity between the
linked topics. Hovering a topic shows its period, documents and
keywords.

## Usage

``` r
plot_topic_evolution(topic_links, height = 700)
```

## Arguments

- topic_links:

  Output of
  [`link_period_topics()`](https://mshin77.github.io/TextAnalysisR/reference/link_period_topics.md).

- height:

  Plot height in pixels (default: 700).

## Value

A plotly object.
