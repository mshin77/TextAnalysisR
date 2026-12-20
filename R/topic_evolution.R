#' @title Calculate Topic Words by Period
#'
#' @description
#' Finds the top words of each topic in each time period with the class-based
#' TF-IDF used by BERTopic. Each topic-period pair is one class:
#' word share in the class times log(1 + average words per class / word count
#' across all classes). Topics stay fixed, so the words show how the content of
#' a topic shifts over time.
#'
#' @param texts Character vector of documents.
#' @param topics Topic of each document.
#' @param periods Period of each document (for example a year or a factor of
#'   year ranges). Factor levels set the period order.
#' @param n_words Number of top words per topic and period (default: 5).
#' @param outlier_topics Topic ids to leave out (default: -1 and 0).
#' @param stop_words Words to remove (default: quanteda English stop words).
#' @param min_docs Keep only words that appear in at least this many documents
#'   (default: 1).
#'
#' @return A tibble with columns topic, period, documents and words.
#'
#' @concept topic-modeling
#' @export
calculate_topic_words_by_period <- function(texts, topics, periods, n_words = 5,
                                            outlier_topics = c(-1, 0),
                                            stop_words = quanteda::stopwords("en"), min_docs = 1) {
  period_levels <- if (is.factor(periods)) levels(periods) else sort(unique(as.character(periods)))
  kept <- !topics %in% outlier_topics
  topic_period <- paste(topics[kept], as.character(periods[kept]), sep = "_")

  period_tokens <- quanteda::tokens(texts[kept], remove_punct = TRUE, remove_symbols = TRUE) %>%
    quanteda::tokens_tolower() %>%
    quanteda::tokens_remove(stop_words) %>%
    quanteda::tokens_select(min_nchar = 2)
  class_matrix <- quanteda::dfm(period_tokens) %>%
    quanteda::dfm_trim(min_docfreq = min_docs) %>%
    quanteda::dfm_group(groups = topic_period) %>%
    as.matrix()
  word_idf <- log(1 + mean(rowSums(class_matrix)) / colSums(class_matrix))
  ctfidf_matrix <- sweep(class_matrix / rowSums(class_matrix), 2, word_idf, "*")

  period_words <- as.data.frame(as.table(ctfidf_matrix), stringsAsFactors = FALSE) %>%
    dplyr::rename(topic_period = "docs", word = "features", score = "Freq") %>%
    dplyr::slice_max(.data$score, n = n_words, by = "topic_period", with_ties = FALSE) %>%
    dplyr::summarize(words = paste(.data$word, collapse = ", "), .by = "topic_period")

  tibble::tibble(topic_period = topic_period) %>%
    dplyr::count(.data$topic_period, name = "documents") %>%
    dplyr::left_join(period_words, by = "topic_period") %>%
    tidyr::separate_wider_delim("topic_period", "_", names = c("topic", "period"), too_many = "merge") %>%
    dplyr::mutate(topic = utils::type.convert(.data$topic, as.is = TRUE),
                  period = factor(.data$period, levels = period_levels)) %>%
    dplyr::arrange(.data$topic, .data$period)
}

#' @title Plot Topic Trend Curves
#'
#' @description
#' Draws each topic's fitted share over time with its uncertainty band and the
#' observed shares, one panel per topic. Periods in which a topic grew or
#' declined are shaded, so the timing of change is visible at a glance. The
#' fitted values can come from any model (for example a Bayesian smooth per
#' topic or a generalized additive model).
#'
#' @param shares Data frame with columns topic, year, fitted, low, high and
#'   share (the observed share, drawn as points).
#' @param change_periods Data frame with columns topic, start, end and
#'   direction ("Increasing", "Decreasing" or "Stable"), one row per period
#'   (default: no periods shaded).
#' @param ncol Number of panel columns (default: 3).
#'
#' @return A ggplot object.
#'
#' @concept topic-modeling
#' @export
plot_topic_trend_curves <- function(shares,
                                    change_periods = data.frame(topic = character(), start = numeric(),
                                                                end = numeric(), direction = character()),
                                    ncol = 3) {
  change_rects <- dplyr::filter(change_periods, .data$direction %in% c("Increasing", "Decreasing"))

  ggplot2::ggplot(shares, ggplot2::aes(x = .data$year, y = .data$fitted)) +
    ggplot2::geom_rect(data = change_rects,
                       ggplot2::aes(xmin = .data$start, xmax = .data$end, ymin = -Inf, ymax = Inf,
                                    fill = .data$direction),
                       inherit.aes = FALSE, alpha = 0.15) +
    ggplot2::geom_ribbon(ggplot2::aes(ymin = .data$low, ymax = .data$high), fill = "grey80") +
    ggplot2::geom_line() +
    ggplot2::geom_point(ggplot2::aes(y = .data$share), size = 1.2) +
    ggplot2::facet_wrap(~ topic, ncol = ncol, scales = "free_y",
                        labeller = ggplot2::label_wrap_gen(width = 35)) +
    ggplot2::scale_fill_manual(values = c(Increasing = "#1b9e77", Decreasing = "#d95f02"),
                               drop = FALSE) +
    ggplot2::scale_y_continuous(labels = scales::percent) +
    ggplot2::labs(x = "Year", y = "Share of Documents", fill = "Change") +
    ggplot2::theme_minimal(base_size = 11) +
    ggplot2::theme(legend.position = "bottom")
}

#' @title Link Topics Across Periods
#'
#' @description
#' Links topics fitted separately in each period (from [fit_temporal_model()])
#' by the cosine similarity of their centroids in the embedding space, for
#' consecutive periods. Because each period has its own topics, a topic can
#' continue, split into several later topics, merge with others, appear, or
#' fade. This is the embedding counterpart of co-word thematic evolution.
#'
#' @param temporal_results The temporal_results element of
#'   [fit_temporal_model()]: one list per period with embeddings,
#'   topic_assignments and topic_keywords.
#' @param min_similarity Smallest cosine similarity drawn as a link
#'   (default: 0.8).
#' @param n_keywords Number of keywords kept in each topic name (default: 3).
#' @param outlier_topics Topic ids to leave out (default: -1 and 0).
#'
#' @return A list with nodes (period, topic, documents, name) and links
#'   (from and to node rows, similarity).
#'
#' @concept topic-modeling
#' @export
link_period_topics <- function(temporal_results, min_similarity = 0.8, n_keywords = 3,
                               outlier_topics = c(-1, 0)) {
  periods <- sort(names(temporal_results))
  nodes <- tibble::tibble()
  centroids <- list()

  for (period in periods) {
    result <- temporal_results[[period]]
    kept <- !result$topic_assignments %in% outlier_topics
    topic_sums <- rowsum(result$embeddings[kept, , drop = FALSE], result$topic_assignments[kept])
    topic_sizes <- as.vector(table(result$topic_assignments[kept])[rownames(topic_sums)])
    topic_centroids <- topic_sums / topic_sizes
    centroids[[period]] <- topic_centroids / sqrt(rowSums(topic_centroids^2))
    top_keywords <- lapply(result$topic_keywords[rownames(topic_sums)], utils::head, n_keywords)
    keyword_text <- vapply(top_keywords, paste, character(1), collapse = ", ")
    nodes <- dplyr::bind_rows(nodes, tibble::tibble(period = period, topic = rownames(topic_sums),
                                                    documents = topic_sizes,
                                                    name = keyword_text))
  }

  nodes <- dplyr::mutate(nodes, node = dplyr::row_number() - 1L)
  links <- tibble::tibble()

  for (i in seq_len(length(periods) - 1)) {
    similarity <- centroids[[i]] %*% t(centroids[[i + 1]])
    linked_cells <- which(similarity >= min_similarity, arr.ind = TRUE)
    links <- dplyr::bind_rows(links, tibble::tibble(
      from_period = periods[i], from_topic = rownames(similarity)[linked_cells[, 1]],
      to_period = periods[i + 1], to_topic = colnames(similarity)[linked_cells[, 2]],
      similarity = similarity[linked_cells]
    ))
  }

  links <- links %>%
    dplyr::left_join(dplyr::select(nodes, from_period = "period", from_topic = "topic", from = "node"),
                     by = c("from_period", "from_topic")) %>%
    dplyr::left_join(dplyr::select(nodes, to_period = "period", to_topic = "topic", to = "node"),
                     by = c("to_period", "to_topic"))

  list(nodes = nodes, links = links)
}

#' @title Plot Topic Evolution
#'
#' @description
#' Draws the links from [link_period_topics()] as a Sankey diagram with one
#' column per period, in the style of co-word thematic evolution maps. Link
#' width is the cosine similarity between the linked topics. Hovering a topic
#' shows its period, documents and keywords.
#'
#' @param topic_links Output of [link_period_topics()].
#' @param height Plot height in pixels (default: 700).
#'
#' @return A plotly object.
#'
#' @concept topic-modeling
#' @export
plot_topic_evolution <- function(topic_links, height = 700) {
  rlang::check_installed("plotly", reason = "to plot topic evolution.")
  nodes <- topic_links$nodes
  links <- topic_links$links
  periods <- unique(nodes$period)
  node_x <- (match(nodes$period, periods) - 1) / max(length(periods) - 1, 1)
  node_rank <- stats::ave(seq_along(nodes$period), nodes$period, FUN = seq_along)
  node_count <- stats::ave(seq_along(nodes$period), nodes$period, FUN = length)
  node_y <- (node_rank - 0.5) / node_count
  node_colors <- grDevices::adjustcolor(scales::hue_pal()(length(periods))[match(nodes$period, periods)],
                                        alpha.f = 0.8)
  link_colors <- grDevices::adjustcolor(node_colors[links$from + 1], alpha.f = 0.35)

  plotly::plot_ly(
    type = "sankey", arrangement = "snap", height = height,
    node = list(label = nodes$name, x = pmin(pmax(node_x, 0.001), 0.999), y = node_y, pad = 8,
                color = node_colors,
                customdata = paste0(nodes$period, ", topic ", nodes$topic, ": ", nodes$documents,
                                    " documents"),
                hovertemplate = "<b>%{label}</b><br>%{customdata}<extra></extra>"),
    link = list(source = links$from, target = links$to, value = links$similarity, color = link_colors,
                hovertemplate = "Cosine similarity: %{value:.2f}<extra></extra>")
  ) %>%
    plotly::layout(font = list(size = 14), margin = list(t = 60)) %>%
    plotly::add_annotations(x = seq(0, 1, length.out = length(periods)), y = 1.06, text = periods,
                            showarrow = FALSE, xref = "paper", yref = "paper", font = list(size = 16))
}
