# Plot Word Contributions to Sentiment

Ranks the words that moved the sentiment score and draws them as
diverging bars, negative to the left and positive to the right.
Document-level scores say how positive a corpus is; this says which
words made it so, which is also how a lexicon misfire becomes visible.
General-purpose lexicons are built on non-academic text, so a word
carrying domain meaning in education research can be scored on its
everyday sense instead.

## Usage

``` r
plot_sentiment_contribution(
  contributions,
  top_n = 20,
  title = "Word Contributions to Sentiment"
)
```

## Arguments

- contributions:

  Data frame with `word`, `contribution`, and `sentiment` columns, as
  returned in `word_contributions` by
  [`sentiment_lexicon_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_lexicon_analysis.md).

- top_n:

  Words to show, taken by absolute contribution (default 20).

- title:

  Plot title.

## Value

A ggplot2 diverging bar chart.

## See also

[`sentiment_lexicon_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_lexicon_analysis.md)
for the input;
[`plot_weighted_log_odds()`](https://mshin77.github.io/TextAnalysisR/reference/plot_weighted_log_odds.md)
to compare word use between groups instead.
