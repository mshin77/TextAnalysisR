# Plot Readability Distribution

Creates a boxplot showing the overall distribution of a readability
metric.

## Usage

``` r
plot_readability_distribution(readability_data, metric, title = NULL)
```

## Arguments

- readability_data:

  Data frame from calculate_text_readability()

- metric:

  Metric to plot (e.g., "flesch", "flesch_kincaid", "gunning_fog")

- title:

  Plot title (default: auto-generated)

## Value

A plotly boxplot

## Examples

``` r
# \donttest{
data(SpecialEduTech, package = "TextAnalysisR")
texts <- SpecialEduTech$abstract[1:20]
readability <- calculate_text_readability(texts)
#> Warning: 1 of 20 document(s) average over 40 words per sentence; readability scores for these (sentence_flag = TRUE) may reflect missing sentence boundaries.
plot <- plot_readability_distribution(readability, "flesch")
print(plot)

# }
```
