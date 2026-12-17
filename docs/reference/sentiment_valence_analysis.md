# Valence-Shifter Sentiment Analysis

Scores documents with sentimentr, which weights each polarized word by
the negators, amplifiers, de-amplifiers, and adversative conjunctions
around it before aggregating by sentence. Bare lexicon counting reads
"not bad at all" as negative; this returns a positive value.

Scores are unbounded, so compare within a corpus rather than against a
fixed scale. `magnitude` is the mean absolute sentence score, computed
here rather than returned by sentimentr.

## Usage

``` r
sentiment_valence_analysis(
  texts,
  doc_names = NULL,
  neutral_cutoff = 0,
  polarity_dt = NULL,
  neutral_terms = character(0)
)
```

## Arguments

- texts:

  Character vector of document texts.

- doc_names:

  Optional document identifiers, defaulting to positional names.

- neutral_cutoff:

  Absolute score below which a document is called neutral. Defaults to
  0, classifying by sign only.

- polarity_dt:

  Optional custom polarity table from
  [`sentimentr::update_polarity_table()`](https://rdrr.io/pkg/sentimentr/man/as_key.html).
  When NULL, the sentimentr default table is used without
  `neutral_terms`.

- neutral_terms:

  Words dropped from the default polarity table because they describe
  the topic, such as "disability" and "intervention"; the polarity drop
  is ignored when `polarity_dt` is given. Of these, "significant" and
  "significantly" are also dropped from
  [`lexicon::hash_valence_shifters`](https://rdrr.io/pkg/lexicon/man/hash_valence_shifters.html),
  so the statistical sense stops amplifying; "severe" keeps its role.
  Default `character(0)` keeps them;
  [`domain_neutral_terms()`](https://mshin77.github.io/TextAnalysisR/reference/domain_neutral_terms.md)
  is the app's list.

## Value

A list with the same shape as
[`sentiment_lexicon_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_lexicon_analysis.md):

- document_sentiment:

  Data frame with `document`, `sentiment_score`, `magnitude`,
  `sentences`, and `sentiment`

- emotion_scores:

  NULL; valence scoring carries no emotion categories

- summary_stats:

  Document counts, coverage, polarized-token rate, mean score

- lexicon_used:

  "sentimentr"

- feature_type:

  "words"

## See also

[`sentiment_lexicon_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_lexicon_analysis.md)
for bing/afinn/nrc scoring
