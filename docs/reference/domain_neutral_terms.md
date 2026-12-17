# Topic Words Treated as Neutral in Sentiment Scoring

Words that describe special-education and statistical topics rather than
an evaluation (such as "disability", "intervention", "significant").
Pass the result to `neutral_terms` in
[`sentiment_lexicon_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_lexicon_analysis.md)
or
[`sentiment_valence_analysis()`](https://mshin77.github.io/TextAnalysisR/reference/sentiment_valence_analysis.md)
to leave them unscored.

## Usage

``` r
domain_neutral_terms()
```

## Value

Character vector of words.

## Examples

``` r
head(domain_neutral_terms())
#> [1] "disability"   "disabilities" "disabled"     "disorder"     "disorders"   
#> [6] "impaired"    
```
