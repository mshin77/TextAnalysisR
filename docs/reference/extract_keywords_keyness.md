# Extract Keywords Using Statistical Keyness

Extracts distinctive keywords by comparing a target document group with
the rest, reporting significance (G-squared by default,
Benjamini-Hochberg adjusted p-value) alongside an effect size (Log
Ratio).

## Usage

``` r
extract_keywords_keyness(
  dfm,
  target,
  top_n = 20,
  measure = "lr",
  min_count = 0,
  rank_by = c("score", "log_ratio"),
  significant_only = FALSE
)
```

## Arguments

- dfm:

  A quanteda dfm object

- target:

  Target document indices or logical vector

- top_n:

  Number of top keywords to extract (default: 20)

- measure:

  Keyness measure: "lr" (log-likelihood G-squared), "chi2", "exact"
  (Fisher's exact odds ratio), or "pmi" (default: "lr")

- min_count:

  Minimum total term frequency for a term to be reported; statistics and
  corpus sizes use the full matrix (default: 0, no pruning)

- rank_by:

  "score" ranks by the keyness statistic; "log_ratio" ranks by the
  absolute Log Ratio effect size (default: "score")

- significant_only:

  Logical; keep only terms with adjusted p below 0.05 (default: FALSE)

## Value

Data frame with columns: Keyword, Keyness_Score, Target_Count,
Reference_Count, Target_per_10k, Reference_per_10k, Log_Ratio (log2
ratio of normalized frequencies; zero counts set to 0.5), and P_Adjusted
(Benjamini-Hochberg). A non-empty result carries the keyness measure in
`attr(, "measure")`, which
[`plot_keyness_keywords()`](https://mshin77.github.io/TextAnalysisR/reference/plot_keyness_keywords.md)
reads for its labels.

## References

Hardie, A. (2014). Log Ratio: an informal introduction. ESRC Centre for
Corpus Approaches to Social Science (CASS), Lancaster University.

Gabrielatos, C. (2018). Keyness analysis: nature, metrics and
techniques. In C. Taylor & A. Marchi (Eds.), Corpus Approaches to
Discourse (pp. 225-258). Routledge.

## Examples

``` r
# \donttest{
abstracts <- TextAnalysisR::SpecialEduTech$abstract[1:10]
dfm_object <- quanteda::dfm(quanteda::tokens(quanteda::corpus(abstracts)))
keywords <- extract_keywords_keyness(dfm_object, target = 1)
print(keywords)
#>              Keyword Keyness_Score Target_Count Reference_Count Target_per_10k
#> 1           approach      8.225973            3               1       333.3333
#> 2                alp      5.789556            2               0       222.2222
#> 3  learning-disabled      5.789556            2               0       222.2222
#> 4               when      2.364533            2               3       222.2222
#> 5         advantages      1.337108            1               0       111.1111
#> 6            advised      1.337108            1               0       111.1111
#> 7           although      1.337108            1               0       111.1111
#> 8            caution      1.337108            1               0       111.1111
#> 9           choosing      1.337108            1               0       111.1111
#> 10     circumstances      1.337108            1               0       111.1111
#> 11          clinical      1.337108            1               0       111.1111
#> 12          concepts      1.337108            1               0       111.1111
#> 13          deficits      1.337108            1               0       111.1111
#> 14       demonstrate      1.337108            1               0       111.1111
#> 15         fractions      1.337108            1               0       111.1111
#> 16               has      1.337108            1               0       111.1111
#> 17              have      1.337108            1               0       111.1111
#> 18       instigation      1.337108            1               0       111.1111
#> 19               its      1.337108            1               0       111.1111
#> 20            memory      1.337108            1               0       111.1111
#>    Reference_per_10k Log_Ratio P_Adjusted
#> 1           8.467401  5.298903  0.7310399
#> 2           0.000000  5.713940  0.7310399
#> 3           0.000000  5.713940  0.7310399
#> 4          25.402202  3.128978  0.7310399
#> 5           0.000000  4.713940  0.7310399
#> 6           0.000000  4.713940  0.7310399
#> 7           0.000000  4.713940  0.7310399
#> 8           0.000000  4.713940  0.7310399
#> 9           0.000000  4.713940  0.7310399
#> 10          0.000000  4.713940  0.7310399
#> 11          0.000000  4.713940  0.7310399
#> 12          0.000000  4.713940  0.7310399
#> 13          0.000000  4.713940  0.7310399
#> 14          0.000000  4.713940  0.7310399
#> 15          0.000000  4.713940  0.7310399
#> 16          0.000000  4.713940  0.7310399
#> 17          0.000000  4.713940  0.7310399
#> 18          0.000000  4.713940  0.7310399
#> 19          0.000000  4.713940  0.7310399
#> 20          0.000000  4.713940  0.7310399
# }
```
