# Top Words of Each Topic

Lists the highest-scoring words of each topic from
[`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md).

## Usage

``` r
top_topic_words(word_scores, n = 10)
```

## Arguments

- word_scores:

  Matrix from
  [`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md).

- n:

  Words per topic (default 10).

## Value

A named list with one named numeric vector of scores per topic.

## See also

[`score_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/score_topic_words.md)
