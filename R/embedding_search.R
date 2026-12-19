#' @title Search Clustering Settings for Embedding Topics
#'
#' @description
#' Fits each UMAP and HDBSCAN setting with several seeds, like `stm::searchK`
#' for embedding topics. Chooses the setting with the most topics among those
#' with seed ARI >= `min_ari` and outlier share <= `max_outlier_share`.
#'
#' @param texts Character vector of documents.
#' @param embeddings Embedding matrix, one row per text.
#' @param embedding_model Embedding model name (default: "all-MiniLM-L6-v2").
#' @param umap_neighbors UMAP neighbor counts to try (default: 10, 15, 20).
#' @param umap_n_components UMAP dimensions to try (default: 2, 5).
#' @param min_cluster_size HDBSCAN minimum cluster sizes to try (default: 15).
#' @param min_samples HDBSCAN min_samples values to try (default: 1, 3, 5, 8, 10, 15).
#' @param cluster_selection_method HDBSCAN selection methods to try (default: "eom").
#' @param seeds Seeds fitted for every setting, at least two (default: 123, 124, 125).
#' @param groups Optional group of each text (for example the database), for the topic-group NMI.
#' @param min_ari Lowest mean seed ARI for a stable setting (default: 0.65; Steinley, 2004).
#' @param max_outlier_share Highest outlier share allowed (default: 0.30).
#' @param verbose Logical, if TRUE, prints progress messages.
#'
#' @return A list with `results` (one row per setting), `chosen` (the chosen
#'   row), `runs` (topic labels per setting and seed, 0 = outlier), `min_ari`
#'   and `max_outlier_share`.
#'
#' @concept topic-modeling
#' @seealso [plot_embedding_search()], [fit_embedding_model()], [find_optimal_k()]
#' @export
#' @examples
#' if (interactive()) {
#'   embeddings <- generate_embeddings(texts)
#'   search <- search_embedding_topics(texts, embeddings, min_cluster_size = 15)
#'   search$results
#'   search$chosen
#'   plot_embedding_search(search)
#' }
search_embedding_topics <- function(texts,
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
                                    max_outlier_share = 0.30,
                                    verbose = TRUE) {
  if (length(unique(seeds)) < 2) stop("seeds must hold at least two different values to measure stability.")

  runs <- tidyr::crossing(umap_neighbors, umap_n_components, min_cluster_size, min_samples,
                          cluster_selection_method, seed = unique(seeds)) %>%
    dplyr::mutate(run = dplyr::row_number(),
                  setting = dplyr::consecutive_id(.data$umap_neighbors, .data$umap_n_components,
                                                  .data$min_cluster_size, .data$min_samples,
                                                  .data$cluster_selection_method))
  labels <- list()
  topics <- c()
  outlier_share <- c()
  smallest_topic <- c()
  group_nmi <- c()

  for (i in runs$run) {
    if (verbose) message("Fitting run ", i, " of ", nrow(runs))
    fit <- fit_embedding_model(texts,
                               method = "umap_hdbscan",
                               backend = "python",
                               embedding_model = embedding_model,
                               precomputed_embeddings = embeddings,
                               umap_neighbors = runs$umap_neighbors[i],
                               umap_n_components = runs$umap_n_components[i],
                               umap_min_dist = 0,
                               min_topic_size = runs$min_cluster_size[i],
                               min_samples = runs$min_samples[i],
                               cluster_selection_method = runs$cluster_selection_method[i],
                               seed = runs$seed[i],
                               verbose = FALSE)
    labels[[i]] <- fit$topic_assignments
    clustered <- labels[[i]] != 0
    topics[i] <- length(unique(labels[[i]][clustered]))
    outlier_share[i] <- mean(!clustered)
    smallest_topic[i] <- min(table(labels[[i]][clustered]))
    group_nmi[i] <- if (is.null(groups)) NA_real_ else
      aricode::NMI(factor(labels[[i]][clustered]), factor(groups[clustered]))
  }
  runs$labels <- labels
  runs$topics <- topics
  runs$outlier_share <- outlier_share
  runs$smallest_topic <- smallest_topic
  runs$group_nmi <- group_nmi

  seed_pairs <- dplyr::inner_join(dplyr::select(runs, "setting", "seed", "run"),
                                  dplyr::select(runs, "setting", "seed", "run"),
                                  by = "setting", relationship = "many-to-many") %>%
    dplyr::filter(.data$seed.x < .data$seed.y)
  seed_pairs$ari <- mapply(aricode::ARI, labels[seed_pairs$run.x], labels[seed_pairs$run.y])
  seed_ari <- dplyr::summarize(seed_pairs, seed_ari = round(mean(.data$ari), 3), .by = "setting")

  results <- runs %>%
    dplyr::summarize(topics = stats::median(.data$topics),
                     outlier_share = round(mean(.data$outlier_share), 3),
                     smallest_topic = min(.data$smallest_topic),
                     group_nmi = round(mean(.data$group_nmi), 3),
                     .by = c("setting", "umap_neighbors", "umap_n_components", "min_cluster_size",
                             "min_samples", "cluster_selection_method")) %>%
    dplyr::left_join(seed_ari, by = "setting") %>%
    dplyr::arrange(dplyr::desc(.data$seed_ari))

  chosen <- results %>%
    dplyr::filter(.data$seed_ari >= min_ari, .data$outlier_share <= max_outlier_share) %>%
    dplyr::arrange(dplyr::desc(.data$topics), dplyr::desc(.data$seed_ari)) %>%
    dplyr::slice_head(n = 1)

  list(results = results,
       chosen = chosen,
       runs = runs,
       min_ari = min_ari,
       max_outlier_share = max_outlier_share)
}


#' @title Plot Embedding Topic Search
#'
#' @description
#' Plots topics against seed ARI for each setting from [search_embedding_topics()].
#' Point size is the outlier share; the chosen setting is circled.
#'
#' @param search_result The list returned by [search_embedding_topics()].
#'
#' @return A ggplot object.
#'
#' @concept topic-modeling
#' @export
plot_embedding_search <- function(search_result) {
  ggplot2::ggplot(search_result$results, ggplot2::aes(x = .data$topics, y = .data$seed_ari)) +
    ggplot2::geom_hline(yintercept = search_result$min_ari, linetype = "dashed", color = "gray50") +
    ggplot2::geom_point(ggplot2::aes(size = .data$outlier_share), color = "#4269BF", alpha = 0.8) +
    ggplot2::geom_point(data = search_result$chosen, size = 10, shape = 1, color = "#D55E00", stroke = 1.2) +
    ggplot2::scale_x_continuous(breaks = scales::breaks_pretty()) +
    ggplot2::labs(x = "Number of Topics", y = "Mean ARI Between Seeds", size = "Outlier Share") +
    ggplot2::theme_minimal(base_size = 14)
}
