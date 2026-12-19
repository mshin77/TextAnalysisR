# Search Clustering Settings for Embedding Topics

Fits each UMAP and HDBSCAN setting with several seeds, like
[`stm::searchK`](https://rdrr.io/pkg/stm/man/searchK.html) for embedding
topics. Chooses the setting with the most topics among those with seed
ARI \>= `min_ari` and outlier share \<= `max_outlier_share`.

## Usage

``` r
search_embedding_topics(
  texts,
  embeddings,
  embedding_model = "all-MiniLM-L6-v2",
  umap_neighbors = c(10, 15, 20),
  umap_n_components = c(2, 5),
  min_cluster_size = 15,
  min_samples = c(1, 3, 5, 8, 10, 15),
  cluster_selection_method = "eom",
  seeds = c(123, 124, 125),
  groups = NULL,
  min_ari = 0.65,
  max_outlier_share = 0.3,
  verbose = TRUE
)
```

## Arguments

- texts:

  Character vector of documents.

- embeddings:

  Embedding matrix, one row per text.

- embedding_model:

  Embedding model name (default: "all-MiniLM-L6-v2").

- umap_neighbors:

  UMAP neighbor counts to try (default: 10, 15, 20).

- umap_n_components:

  UMAP dimensions to try (default: 2, 5).

- min_cluster_size:

  HDBSCAN minimum cluster sizes to try (default: 15).

- min_samples:

  HDBSCAN min_samples values to try (default: 1, 3, 5, 8, 10, 15).

- cluster_selection_method:

  HDBSCAN selection methods to try (default: "eom").

- seeds:

  Seeds fitted for every setting, at least two (default: 123, 124, 125).

- groups:

  Optional group of each text (for example the database), for the
  topic-group NMI.

- min_ari:

  Lowest mean seed ARI for a stable setting (default: 0.65; Steinley,
  2004).

- max_outlier_share:

  Highest outlier share allowed (default: 0.30).

- verbose:

  Logical, if TRUE, prints progress messages.

## Value

A list with `results` (one row per setting), `chosen` (the chosen row),
`runs` (topic labels per setting and seed, 0 = outlier), `min_ari` and
`max_outlier_share`.

## See also

[`plot_embedding_search()`](https://mshin77.github.io/TextAnalysisR/reference/plot_embedding_search.md),
[`fit_embedding_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_embedding_model.md),
[`find_optimal_k()`](https://mshin77.github.io/TextAnalysisR/reference/find_optimal_k.md)

## Examples

``` r
if (interactive()) {
  embeddings <- generate_embeddings(texts)
  search <- search_embedding_topics(texts, embeddings, min_cluster_size = 15)
  search$results
  search$chosen
  plot_embedding_search(search)
}
```
