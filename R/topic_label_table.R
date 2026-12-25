#' @title Topic Label Table for Coders
#'
#' @description
#' Builds one row per topic for coders to label: the LLM label, a
#' `custom_label` column left empty, Coder 2 columns, counts, top words,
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
#' @param n_examples Representative texts per topic, closest to its center
#'   (default 10). Texts can be sentences, responses, documents or dialogue turns.
#' @param shares Optional share of its topic in each text (`theta`). When given,
#'   the representative texts are those with the highest share.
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
                              top_words = NULL, participants = NULL, n_examples = 10, shares = NULL) {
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
    dplyr::mutate(similarity = round(shares[match(unit_id, ids)] %||% rowSums(unit_vectors[unit_id, , drop = FALSE] *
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
    dplyr::mutate(custom_label = "", coder2_check = "", coder2_note = "") %>%
    dplyr::relocate(topic, llm_label, custom_label, coder2_check, coder2_note, llm_definition,
                    sentences, percent, clustered_sentences, reassigned_sentences, participants) %>%
    dplyr::arrange(dplyr::desc(sentences))
}

#' @title Write the Topic Label Table to Excel
#'
#' @description
#' Saves a [topic_label_table()] as a one-sheet Excel workbook with the same
#' columns. Coder 1 leaves `custom_label` empty to keep the LLM label or types
#' a revised one (paste another topic's label to merge topics, or type a new name).
#' Coder 2 picks "agree" or "revise" in `coder2_check` from a dropdown and,
#' for "revise", writes the suggested label and reason in `coder2_note`.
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
  book <- openxlsx::createWorkbook()
  openxlsx::addWorksheet(book, "Sheet 1")
  openxlsx::writeData(book, "Sheet 1", labels_tab)
  openxlsx::dataValidation(book, "Sheet 1", cols = match("coder2_check", names(labels_tab)),
                           rows = 2:(nrow(labels_tab) + 1), type = "list", value = '"agree,revise"')
  openxlsx::saveWorkbook(book, file, overwrite = TRUE)
  invisible(file)
}
