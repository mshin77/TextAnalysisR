#' @title Topic Label Table for Coders
#'
#' @description
#' Builds one row per topic for coders to label: the LLM label, a
#' `custom_label` column prefilled with it, Coder 2 columns, counts, top words,
#' and the sentences closest to the topic's center. Works for embedding topic
#' models (pass embeddings and the HDBSCAN core) and for STM (pass the
#' document-topic proportions `theta`).
#'
#' @param texts Named character vector of texts; names are unit IDs.
#' @param topics Topic of each text, `NA` for texts in no topic.
#' @param vectors Numeric matrix, one row per text: embeddings or `theta`.
#' @param core Logical, texts used for topic centers and representative
#'   sentences. Defaults to every text with a topic; pass the clustered (not
#'   reassigned) texts for an embedding model.
#' @param labels Optional data frame from [suggest_group_labels()] with
#'   `group`, `label` and `definition`.
#' @param top_words Optional named character vector of top words, one string
#'   per topic.
#' @param participants Optional participant or document ID of each text.
#' @param n_examples Representative sentences per topic (default 10).
#'
#' @return A tibble, one row per topic, largest first, with `topic`,
#'   `llm_label`, `custom_label`, `coder2_check`, `coder2_note`,
#'   `llm_definition`, counts, `top_words`, and `similarity_k`/`sentence_k`
#'   pairs.
#'
#' @seealso [write_label_workbook()], [suggest_group_labels()],
#'   [validate_categories()]
#' @concept qualitative-coding
#' @export
topic_label_table <- function(texts, topics, vectors, core = !is.na(topics), labels = NULL,
                              top_words = NULL, participants = NULL, n_examples = 10) {
  ids <- names(texts)
  units <- tibble::tibble(unit_id = ids, topic = as.character(topics), core = core & !is.na(topics),
                          participant = participants %||% ids, unit_text = unname(as.character(texts)))
  units <- units[!is.na(units$topic), ]

  unit_vectors <- as.matrix(vectors) / sqrt(rowSums(as.matrix(vectors)^2))
  rownames(unit_vectors) <- ids
  core_units <- units[units$core, ]
  centroids <- rowsum(unit_vectors[core_units$unit_id, , drop = FALSE], core_units$topic)
  centroids <- centroids / sqrt(rowSums(centroids^2))

  representative <- core_units %>%
    dplyr::mutate(similarity = round(rowSums(unit_vectors[unit_id, , drop = FALSE] *
                                               centroids[topic, , drop = FALSE]), 3)) %>%
    dplyr::slice_max(similarity, n = n_examples, by = topic, with_ties = FALSE) %>%
    dplyr::mutate(rank = dplyr::row_number(), .by = topic) %>%
    dplyr::select(topic, rank, similarity, sentence = unit_text) %>%
    tidyr::pivot_wider(names_from = rank, values_from = c(similarity, sentence), names_vary = "slowest")

  labels <- labels %||% tibble::tibble(group = character(0), label = character(0),
                                       definition = character(0))
  label_cols <- tibble::tibble(topic = labels$group, llm_label = labels$label,
                               llm_definition = labels$definition)
  word_cols <- tibble::tibble(topic = names(top_words) %||% character(0),
                              top_words = unname(top_words) %||% character(0))

  units %>%
    dplyr::summarize(sentences = dplyr::n(), clustered_sentences = sum(core),
                     participants = dplyr::n_distinct(participant), .by = topic) %>%
    dplyr::mutate(percent = round(100 * sentences / length(texts), 2),
                  reassigned_sentences = sentences - clustered_sentences, .after = clustered_sentences) %>%
    dplyr::left_join(label_cols, by = "topic") %>%
    dplyr::left_join(word_cols, by = "topic") %>%
    dplyr::left_join(representative, by = "topic") %>%
    dplyr::mutate(custom_label = dplyr::coalesce(llm_label, ""), coder2_check = "", coder2_note = "") %>%
    dplyr::relocate(topic, llm_label, custom_label, coder2_check, coder2_note, llm_definition,
                    sentences, percent, clustered_sentences, reassigned_sentences, participants) %>%
    dplyr::arrange(dplyr::desc(sentences))
}

#' @title Write the Topic Label Table to Excel With Dropdowns
#'
#' @description
#' Saves a [topic_label_table()] as an Excel workbook. `custom_label` gets a
#' dropdown of every LLM label (pick one to merge topics, or type a new name)
#' and `coder2_check` a dropdown of "agree" and "revise".
#'
#' @param labels_tab A table from [topic_label_table()].
#' @param file Path of the `.xlsx` file to write.
#'
#' @return The file path, invisibly.
#'
#' @seealso [topic_label_table()]
#' @concept qualitative-coding
#' @export
write_label_workbook <- function(labels_tab, file) {
  if (!requireNamespace("openxlsx", quietly = TRUE)) {
    stop("Package 'openxlsx' is required to write the label workbook.", call. = FALSE)
  }
  n_topics <- nrow(labels_tab)
  label_rows <- 2:(n_topics + 1)
  label_cols <- match(c("custom_label", "coder2_check"), names(labels_tab))
  choices <- tibble::tibble(llm_label = c(labels_tab$llm_label, rep(NA, max(0, 2 - n_topics))),
                            check = c("agree", "revise", rep(NA, max(0, n_topics - 2))))
  book <- openxlsx::buildWorkbook(list(topics = labels_tab, choices = choices))
  openxlsx::dataValidation(book, "topics", cols = label_cols[1], rows = label_rows, type = "list",
                           value = sprintf("'choices'!$A$2:$A$%d", n_topics + 1), showErrorMsg = FALSE)
  openxlsx::dataValidation(book, "topics", cols = label_cols[2], rows = label_rows, type = "list",
                           value = "'choices'!$B$2:$B$3")
  openxlsx::saveWorkbook(book, file, overwrite = TRUE)
  invisible(file)
}
