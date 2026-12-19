# Calculate Weighted Log Odds Ratio

Computes weighted log odds ratios with the "Fightin' Words" method via
the tidylo package. This method weights log odds by variance (z-score)
to identify words that reliably distinguish between groups, accounting
for sampling variability.

tidylo estimates the informative Dirichlet prior from the pooled corpus
counts and compares each group with the pooled corpus, so the z-scores
are not directly comparable with a background-corpus prior.

## Usage

``` r
calculate_weighted_log_odds(dfm_object, group_var, top_n = 10, min_count = 5)
```

## Arguments

- dfm_object:

  A quanteda dfm object

- group_var:

  Character, name of the document variable to group by

- top_n:

  Number of top terms to return per group (default: 10)

- min_count:

  Minimum total count for a term to be included (default: 5)

## Value

A data frame with the grouping variable, feature, n, log_odds_weighted
(from tidylo::bind_log_odds), and significant (TRUE when the
Benjamini-Hochberg adjusted two-sided p-value of the z-score is below
0.05)

## Examples

``` r
# \donttest{
if (requireNamespace("tidylo", quietly = TRUE)) {
  articles <- TextAnalysisR::SpecialEduTech[1:20, ]
  dfm_object <- quanteda::dfm(quanteda::tokens(articles$abstract))
  quanteda::docvars(dfm_object, "reference_type") <- articles$reference_type
  weighted_odds <- calculate_weighted_log_odds(dfm_object, "reference_type",
                                                top_n = 5)
}
# }
```
