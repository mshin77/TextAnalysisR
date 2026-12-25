# Score the Words of Each Topic

Scores every word in every topic with c-TF-IDF, the BERTopic word
weighting: a word scores high when it is frequent in one topic and rare
across topics. Use it to describe topics again after merging them. Words
are lowercase and at least two characters long.

## Usage

``` r
score_topic_words(texts, topics, stop_words = quanteda::stopwords("en"))
```

## Arguments

- texts:

  Character vector of texts.

- topics:

  Topic of each text, `NA` for texts in no topic. Texts in no topic
  count as one background group and get no row.

- stop_words:

  Words to leave out (default: quanteda's Snowball English list). Use
  `"english"` for the built-in list and word splitting of BERTopic
  models (needs Python with scikit-learn), or `character(0)` for none.

## Value

A numeric matrix with one row per topic and one column per word.

## References

Grootendorst, M. (2022). BERTopic: Neural topic modeling with a
class-based TF-IDF procedure.
[doi:10.48550/arXiv.2203.05794](https://doi.org/10.48550/arXiv.2203.05794)

## See also

[`top_topic_words()`](https://mshin77.github.io/TextAnalysisR/reference/top_topic_words.md),
[`plot_topic_hierarchy()`](https://mshin77.github.io/TextAnalysisR/reference/plot_topic_hierarchy.md)

## Examples

``` r
texts <- c("Text to speech helps reading", "Speech tools read text aloud",
           "Training takes time", "Time and training cost money")
scores <- score_topic_words(texts, c("g1", "g1", "g2", "g2"))
top_topic_words(scores, n = 3)
#> $g1
#>      text    speech     helps 
#> 0.3576529 0.3576529 0.2441361 
#> 
#> $g2
#>  training      time     takes 
#> 0.4598394 0.4598394 0.3138892 
#> 
```
