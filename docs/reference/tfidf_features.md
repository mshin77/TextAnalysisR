# Word Features for Pattern Confirmation

Builds a TF-IDF word table, one row per text, to use as features in
[`validate_categories()`](https://mshin77.github.io/TextAnalysisR/reference/validate_categories.md).
Categories found by clustering embeddings are then tested on a different
representation: a theme with high F1 on words has its own vocabulary,
not only a region of the embedding space.

## Usage

``` r
tfidf_features(texts, min_docfreq = 2, stop_words = "en")
```

## Arguments

- texts:

  Character vector of texts, one per unit.

- min_docfreq:

  Keep words used in at least this many texts (default 2).

- stop_words:

  Stop word list passed to
  [`quanteda::stopwords()`](https://rdrr.io/pkg/stopwords/man/stopwords.html)
  (default "en").

## Value

A numeric matrix with one row per text and one column per word, TF-IDF
weighted and scaled to unit length; texts with no remaining words are
rows of zeros.

## See also

[`validate_categories()`](https://mshin77.github.io/TextAnalysisR/reference/validate_categories.md)
