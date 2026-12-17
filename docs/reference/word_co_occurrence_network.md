# Analyze and Visualize Word Co-occurrence Networks

This function creates a word co-occurrence network based on a
document-feature matrix (dfm).

## Usage

``` r
word_co_occurrence_network(
  dfm_object,
  doc_var = NULL,
  co_occur_n = 50,
  edge_metric = c("count", "pmi"),
  top_node_n = 30,
  nrows = 1,
  height = 800,
  width = 900,
  node_label_size = 22,
  community_method = "leiden",
  node_size_by = "degree",
  node_palette = NULL,
  edge_color = "#5C5CFF",
  node_color_by = "community",
  seed = 123,
  category_params = NULL,
  normalized = FALSE
)
```

## Arguments

- dfm_object:

  A quanteda document-feature matrix (dfm).

- doc_var:

  A document-level metadata variable (default: NULL).

- co_occur_n:

  Minimum co-occurrence count (default: 50). A heuristic default; vary
  it to check edge-count sensitivity.

- edge_metric:

  Edge weight: "count" (default, raw co-occurrence) or "pmi"
  (document-level pointwise mutual information, \\\log_2(n\_{xy} N /
  (df_x df_y))\\, where \\n\_{xy}\\ is the number of documents
  containing both terms, \\N\\ the number of documents, and \\df\\ each
  term's document frequency; zero means independence and only
  positive-PMI pairs are kept). Only the 1000 most frequent terms enter
  the pairwise computation.

- top_node_n:

  Number of top nodes to display (default: 30).

- nrows:

  Number of rows to display in the table (default: 1).

- height:

  The height of the resulting Plotly plot, in pixels (default: 800).

- width:

  The width of the resulting Plotly plot, in pixels (default: 900).

- node_label_size:

  Maximum font size for node labels in pixels (default: 22).

- community_method:

  Community detection method: "leiden" (default) or "louvain".

- node_size_by:

  Node sizing method: "degree", "betweenness", "closeness",
  "eigenvector", or "fixed" (default: "degree").

- node_palette:

  Character vector of hex colors for nodes; the default palette is used
  when NULL.

- edge_color:

  Hex color for network edges.

- node_color_by:

  Node coloring method: "community" or "frequency" (default:
  "community").

- seed:

  Integer seed for the force-directed layout, so the plot is
  reproducible (default: 123).

- category_params:

  Optional named list of category-specific parameters. Each element
  should be a list with `co_occur_n` and `top_node_n` values for that
  category (default: NULL).

- normalized:

  Logical; if TRUE, degree and harmonic closeness are divided by n - 1
  (default: FALSE).

## Value

A list containing the ggplot2 plot, a table, and a summary.

## See also

Other semantic:
[`word_correlation_network()`](https://mshin77.github.io/TextAnalysisR/reference/word_correlation_network.md)

## Examples

``` r
if (interactive()) {
  df <- TextAnalysisR::SpecialEduTech

  united_tbl <- TextAnalysisR::unite_cols(df, listed_vars = c("title", "abstract"))

  tokens <- TextAnalysisR::prep_texts(united_tbl, text_field = "united_texts")

  dfm_object <- quanteda::dfm(tokens)

  word_co_occurrence_network_results <- TextAnalysisR::word_co_occurrence_network(
                                        dfm_object,
                                        doc_var = NULL,
                                        co_occur_n = 50,
                                        top_node_n = 30,
                                        nrows = 1,
                                        height = 800,
                                        width = 900,
                                        community_method = "leiden")
  print(word_co_occurrence_network_results$plot)
  print(word_co_occurrence_network_results$table)
  print(word_co_occurrence_network_results$summary)
}
```
