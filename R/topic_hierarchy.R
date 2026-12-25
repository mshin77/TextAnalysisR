#' @keywords internal
.plain_words <- function(word_scores, n = 10) {
  words <- top_topic_words(word_scores, n = n)
  return(vapply(words, function(x) paste(names(x), collapse = ", "), character(1)))
}

#' @keywords internal
.compare_topic_words <- function(word_scores) {
  word_vectors <- word_scores / sqrt(rowSums(word_scores^2))
  return(word_vectors %*% t(word_vectors))
}

#' @keywords internal
.compare_topic_meaning <- function(vectors, topics) {
  has_topic <- !is.na(topics)
  vectors <- as.matrix(vectors)[has_topic, , drop = FALSE]
  centers <- rowsum(vectors / sqrt(rowSums(vectors^2)), as.character(topics)[has_topic])
  return(tcrossprod(centers / sqrt(rowSums(centers^2))))
}

#' @keywords internal
.closest_topics <- function(similarity, labels, n_closest) {
  pairs <- as.data.frame(as.table(similarity), stringsAsFactors = FALSE)
  names(pairs) <- c("topic", "other", "similarity")
  closest <- pairs %>%
    dplyr::filter(.data$topic != .data$other) %>%
    dplyr::slice_max(.data$similarity, n = n_closest, by = "topic", with_ties = FALSE) %>%
    dplyr::summarize(closest = paste(sprintf("%s (%.2f)", labels[.data$other], .data$similarity),
                                     collapse = ", "), .by = "topic")
  return(tibble::deframe(closest))
}

#' @title Score the Words of Each Topic
#'
#' @description
#' Scores every word in every topic with c-TF-IDF, the BERTopic word weighting:
#' a word scores high when it is frequent in one topic and rare across topics.
#' Use it to describe topics again after merging them. Words are lowercase
#' and at least two characters long.
#'
#' @param texts Character vector of texts.
#' @param topics Topic of each text, `NA` for texts in no topic. Texts in no
#'   topic count as one background group and get no row.
#' @param stop_words Words to leave out (default: quanteda's Snowball English
#'   list). Use `"english"` for the built-in list and word splitting of BERTopic
#'   models (needs Python with scikit-learn), or `character(0)` for none.
#'
#' @return A numeric matrix with one row per topic and one column per word.
#'
#' @references Grootendorst, M. (2022). BERTopic: Neural topic modeling with a
#'   class-based TF-IDF procedure. \doi{10.48550/arXiv.2203.05794}
#'
#' @seealso [top_topic_words()], [plot_topic_hierarchy()]
#' @concept topic-modeling
#' @export
#' @examples
#' texts <- c("Text to speech helps reading", "Speech tools read text aloud",
#'            "Training takes time", "Time and training cost money")
#' scores <- score_topic_words(texts, c("g1", "g1", "g2", "g2"))
#' top_topic_words(scores, n = 3)
score_topic_words <- function(texts, topics, stop_words = quanteda::stopwords("en")) {
  if (length(texts) != length(topics)) stop("texts and topics must have the same length.", call. = FALSE)
  topic_texts <- tapply(texts, dplyr::coalesce(as.character(topics), ""), paste, collapse = " ")
  if (identical(stop_words, "english")) {
    vectorizer <- .py_import("sklearn.feature_extraction.text")$CountVectorizer(stop_words = "english")
    counts <- as.matrix(vectorizer$fit_transform(as.list(unname(topic_texts))))
    dimnames(counts) <- list(names(topic_texts), vectorizer$get_feature_names_out())
  } else {
    counts <- quanteda::tokens(gsub("\u2019", "'", topic_texts), remove_punct = TRUE, remove_symbols = TRUE) %>%
      quanteda::tokens_tolower() %>%
      quanteda::tokens_remove(stop_words) %>%
      quanteda::tokens_select(min_nchar = 2) %>%
      quanteda::dfm() %>%
      as.matrix()
    dimnames(counts) <- list(names(topic_texts), colnames(counts))
  }
  counts <- counts[rowSums(counts) > 0, , drop = FALSE]
  weights <- log(1 + mean(rowSums(counts)) / colSums(counts))
  scores <- sweep(counts / rowSums(counts), 2, weights, "*")
  return(scores[rownames(scores) != "", , drop = FALSE])
}

#' @title Top Words of Each Topic
#'
#' @description
#' Lists the highest-scoring words of each topic from [score_topic_words()].
#'
#' @param word_scores Matrix from [score_topic_words()].
#' @param n Words per topic (default 10).
#'
#' @return A named list with one named numeric vector of scores per topic.
#'
#' @seealso [score_topic_words()]
#' @concept topic-modeling
#' @export
top_topic_words <- function(word_scores, n = 10) {
  top <- lapply(rownames(word_scores), function(topic) {
    scores <- word_scores[topic, ]
    scores[order(-scores)[seq_len(min(n, length(scores)))]]
  })
  return(stats::setNames(top, rownames(word_scores)))
}

#' @title Plot the Topic Hierarchy
#'
#' @description
#' Draws topics as a tree that joins the most similar topics first (Ward linkage
#' on the cosine distance between topics). With `vectors` and `topics`, topics are
#' compared by meaning: the mean embedding of their texts. Without them, topics
#' are compared by words: c-TF-IDF, or the topic-word probabilities of an STM.
#' The tree suggests which topics to read side by side; it does not show that two
#' topics mean the same thing. Hover a topic for its size, top words and closest
#' topic, and a join for its average similarity, Ward distance and two groups.
#'
#' @param word_scores Matrix from [score_topic_words()], or an STM's topic-word
#'   probabilities with topics as row names; at least two topics.
#' @param labels Optional named character vector of topic labels. The default is
#'   the topic and its first three words.
#' @param sizes Optional named vector with the number of texts in each topic.
#' @param level What the tree shows, `"topics"` (default) or `"themes"`.
#' @param unit Name of the texts in the tooltip (default `"sentences"`).
#' @param title Plot title. The default names the basis of the comparison.
#' @param top_words Optional named character vector of words to show, one
#'   comma-separated string per topic, such as the FREX words of an STM. The
#'   default is the highest-scoring words.
#' @param vectors Optional numeric matrix of embeddings, one row per text, to
#'   compare topics by meaning.
#' @param topics Topic of each row of `vectors`, `NA` for texts in no topic.
#'
#' @return A plotly object.
#'
#' @seealso [score_topic_words()], [write_sentence_workbook()]
#' @concept topic-modeling
#' @export
plot_topic_hierarchy <- function(word_scores, labels = NULL, sizes = NULL, level = "topics",
                                 unit = "sentences", title = NULL, top_words = NULL,
                                 vectors = NULL, topics = NULL) {
  if (!requireNamespace("plotly", quietly = TRUE)) {
    stop("Package 'plotly' is required to draw the topic hierarchy.", call. = FALSE)
  }
  if (nrow(word_scores) < 2) stop("The topic hierarchy needs at least two topics.", call. = FALSE)
  by_meaning <- !is.null(vectors)
  basis <- if (by_meaning) "meaning" else "words"
  title <- title %||% paste("Topic Hierarchy by", if (by_meaning) "Similarity in Meaning" else "Word Similarity")
  similarity <- if (by_meaning) .compare_topic_meaning(vectors, topics) else .compare_topic_words(word_scores)
  topics <- rownames(word_scores)
  similarity <- similarity[topics, topics]
  top_words <- top_words[topics] %||% .plain_words(word_scores)
  first_words <- vapply(strsplit(top_words, ", ", fixed = TRUE), function(x) toString(utils::head(x, 3)), character(1))
  labels <- labels %||% stats::setNames(paste0(topics, ": ", first_words), topics)
  tree <- stats::hclust(stats::as.dist(1 - similarity), method = "ward.D2")
  words <- gsub("\n", "<br>", stringr::str_wrap(top_words, 60), fixed = TRUE)
  safe_labels <- stats::setNames(htmltools::htmlEscape(labels[topics]), topics)
  one_level <- sub("s$", "", level)
  tip_heading <- "<span style='font-size:13px;color:#D1D1D1'>%s</span>"
  sizes <- as.integer(sizes[topics])
  size_line <- if (length(sizes) == 0) "" else paste0(
    "<br>", sprintf(tip_heading, paste(sizes, ifelse(sizes == 1, sub("s$", "", unit), unit))))
  topic_tips <- paste0("<b>", safe_labels, "</b>", size_line, "<br><br>",
                       sprintf(tip_heading, "Top words"), "<br>", words, "<br><br>",
                       sprintf(tip_heading, paste("Closest", one_level, "in", basis)), "<br>",
                       .closest_topics(similarity, safe_labels, 1)[topics])

  n_topics <- length(topics)
  join_ids <- n_topics + seq_along(tree$height)
  first_child <- ifelse(tree$merge[, 1] < 0, -tree$merge[, 1], n_topics + tree$merge[, 1])
  second_child <- ifelse(tree$merge[, 2] < 0, -tree$merge[, 2], n_topics + tree$merge[, 2])
  node_x <- c(rep(0, n_topics), tree$height)
  node_y <- c(order(tree$order), rep(NA, n_topics - 1))
  node_topics <- c(safe_labels, rep(NA, n_topics - 1))
  node_members <- as.list(c(topics, rep(NA, n_topics - 1)))
  join_similarity <- numeric(n_topics - 1)
  for (i in seq_along(join_ids)) {
    children <- c(first_child[i], second_child[i])
    node_y[join_ids[i]] <- mean(node_y[children])
    node_topics[join_ids[i]] <- paste(node_topics[children], collapse = "<br>")
    first_members <- node_members[[children[1]]]
    second_members <- node_members[[children[2]]]
    join_similarity[i] <- mean(similarity[first_members, second_members])
    node_members[[join_ids[i]]] <- c(first_members, second_members)
  }
  first_size <- lengths(node_members[first_child])
  second_size <- lengths(node_members[second_child])
  join_title <- paste(first_size, ifelse(first_size == 1, paste(one_level, "joins"), paste(level, "join")),
                      second_size, ifelse(second_size == 1, one_level, level))
  join_scores <- sprintf("Similarity in %s %.2f (average), Ward distance %.2f", basis, join_similarity, tree$height)
  join_tips <- paste0("<b>", join_title, "</b><br>", sprintf(tip_heading, join_scores), "<br><br>",
                      sprintf(tip_heading, "Group 1"), "<br>", node_topics[first_child], "<br><br>",
                      sprintf(tip_heading, "Group 2"), "<br>", node_topics[second_child])

  axis_font <- list(family = "Roboto, sans-serif", size = 16, color = "#3B3B3B")
  plotly::plot_ly() %>%
    plotly::add_segments(x = c(node_x[first_child], node_x[second_child], tree$height),
                         xend = rep(tree$height, 3),
                         y = c(node_y[first_child], node_y[second_child], node_y[first_child]),
                         yend = c(node_y[first_child], node_y[second_child], node_y[second_child]),
                         line = list(color = "#666666", width = 1.5), hoverinfo = "skip") %>%
    plotly::add_markers(x = node_x, y = node_y, text = c(topic_tips, join_tips), hoverinfo = "text",
                        marker = list(color = "#1B6E53", size = 10)) %>%
    plotly::layout(
      title = list(text = title, font = axis_font), font = axis_font, showlegend = FALSE,
      hovermode = "closest", hoverlabel = list(font = list(family = "Roboto, sans-serif", size = 16, color = "#FFFFFF"),
                                               align = "left", bgcolor = "#2C2C2C", bordercolor = "#2C2C2C"),
      xaxis = list(title = list(text = "Distance (Ward Linkage)", font = axis_font),
                   tickfont = axis_font, zeroline = FALSE),
      yaxis = list(title = "", tickvals = seq_len(n_topics), ticktext = unname(safe_labels[tree$order]),
                   tickfont = axis_font, showgrid = FALSE, zeroline = FALSE, automargin = TRUE),
      margin = list(t = 60), paper_bgcolor = "#FFFFFF", plot_bgcolor = "#FFFFFF")
}

#' @title Write Topics and Their Sentences to Excel
#'
#' @description
#' Saves a workbook for reading and comparing topics before merging them. The
#' first sheet has one row per topic with its LLM label, top words and closest topics; the
#' second has one row per text, closest to its topic's center first. Both carry
#' the merged topic and final label, so each text can be followed to its theme.
#' Topics merged into another topic are shaded. Closest topics are compared by
#' meaning with `vectors`, or by words when `word_scores` is given.
#'
#' @param texts Named character vector of texts; names are unit IDs.
#' @param topics Topic of each text before merging, `NA` for texts in no topic.
#' @param vectors Numeric matrix, one row per text: embeddings or `theta`.
#' @param file Path of the `.xlsx` file to write.
#' @param merged Optional named character vector giving the merged topic of each
#'   topic. Empty (default) leaves the column blank.
#' @param labels Optional named character vector giving the final label of each
#'   merged topic.
#' @param llm_labels Optional named character vector giving the LLM label of
#'   each topic before merging.
#' @param sources Optional document or item ID of each text.
#' @param source_name Column name for `sources` (default `"Document"`).
#' @param unit Name of one text (default `"Sentence"`), used for the second
#'   sheet and its columns.
#' @param stop_words Words to leave out of the top words, as in
#'   [score_topic_words()].
#' @param word_scores,top_words Optional topic-word probabilities and top words
#'   of an STM, as in [plot_topic_hierarchy()], used instead of c-TF-IDF.
#' @param shares Optional share of its topic in each text (`theta`), used to
#'   order the texts instead of the distance to the topic's center.
#' @param merged_topics Optional topic of each text after merging, for models
#'   such as STM where a merge can move a text to the merged topic.
#'
#' @return The file path, invisibly.
#'
#' @seealso [score_topic_words()], [plot_topic_hierarchy()],
#'   [write_label_workbook()]
#' @concept qualitative-coding
#' @export
write_sentence_workbook <- function(texts, topics, vectors, file, merged = character(0),
                                    labels = character(0), llm_labels = character(0),
                                    sources = NULL, source_name = "Document", unit = "Sentence",
                                    stop_words = quanteda::stopwords("en"), word_scores = NULL,
                                    top_words = NULL, shares = NULL, merged_topics = NULL) {
  if (!requireNamespace("openxlsx", quietly = TRUE)) {
    stop("Package 'openxlsx' is required to write the sentence workbook.", call. = FALSE)
  }
  units_name <- paste0(unit, "s")
  similarity <- if (is.null(word_scores)) .compare_topic_meaning(vectors, topics) else .compare_topic_words(word_scores)
  word_scores <- word_scores %||% score_topic_words(texts, topics, stop_words = stop_words)
  top_words <- top_words %||% .plain_words(word_scores)
  topic_ids <- stats::setNames(rownames(word_scores), rownames(word_scores))
  closest <- if (length(topic_ids) > 1) .closest_topics(similarity[topic_ids, topic_ids], topic_ids, 3)
             else character(0)

  unit_vectors <- as.matrix(vectors) / sqrt(rowSums(as.matrix(vectors)^2))
  has_topic <- !is.na(topics)
  topic <- unname(as.character(topics))[has_topic]
  kept_vectors <- unit_vectors[has_topic, , drop = FALSE]
  centers <- rowsum(kept_vectors, topic)
  centers <- centers / sqrt(rowSums(centers^2))
  text_similarity <- shares[has_topic] %||% rowSums(kept_vectors * centers[topic, , drop = FALSE])
  merged_topic <- unname(merged_topics)[has_topic] %||% unname(merged[topic])
  topic_order <- unique(topic)[order(suppressWarnings(as.numeric(gsub("\\D", "", unique(topic)))), unique(topic))]

  theme_topic <- function(x) dplyr::coalesce(unname(merged[x]), x)
  topics_sheet <- tibble::tibble(
    Topic = topic_order, `LLM label` = unname(llm_labels[topic_order]), `Top words` = unname(top_words[topic_order]),
    Count = as.integer(table(topic)[topic_order]), `Closest topics` = unname(closest[topic_order]),
    `Merged topic` = unname(merged[topic_order]), `Final label` = unname(labels[theme_topic(topic_order)]))
  names(topics_sheet)[4] <- units_name
  sentences_sheet <- tibble::tibble(
    `Final label` = unname(labels[dplyr::coalesce(merged_topic, topic)]), `Merged topic` = merged_topic, Topic = topic,
    Source = if (is.null(sources)) NA_character_ else as.character(sources)[has_topic],
    Similarity = round(text_similarity, 2),
    Words = lengths(strsplit(trimws(as.character(texts)[has_topic]), "\\s+")),
    Text = unname(as.character(texts))[has_topic],
    ID = names(texts)[has_topic] %||% as.character(which(has_topic)))
  sentences_sheet <- sentences_sheet[order(match(topic, topic_order), -text_similarity), ]
  names(sentences_sheet)[4:8] <- c(source_name, if (is.null(shares)) "Similarity" else "Topic share",
                                 "Words", unit, paste(unit, "ID"))

  book <- openxlsx::createWorkbook()
  header_style <- openxlsx::createStyle(textDecoration = "bold", fgFill = "#EDEDED")
  wrap_style <- openxlsx::createStyle(wrapText = TRUE, valign = "top")
  merged_style <- openxlsx::createStyle(bgFill = "#DCEBFA")
  sheets <- stats::setNames(list(topics_sheet, sentences_sheet), c("Topics", units_name))
  widths <- list(c(10, 40, 50, 12, 34, 15, 45), c(45, 15, 10, 14, 12, 10, 90, 14))
  rules <- c('AND($F2<>"",$F2<>$A2)', 'AND($B2<>"",$B2<>$C2)')
  for (i in seq_along(sheets)) {
    name <- names(sheets)[i]
    cols <- seq_along(sheets[[i]])
    rows <- seq_len(nrow(sheets[[i]])) + 1
    openxlsx::addWorksheet(book, name)
    openxlsx::writeData(book, name, sheets[[i]], headerStyle = header_style, withFilter = TRUE)
    openxlsx::freezePane(book, name, firstRow = TRUE)
    openxlsx::setColWidths(book, name, cols = cols, widths = widths[[i]])
    openxlsx::addStyle(book, name, wrap_style, rows = rows, cols = cols, gridExpand = TRUE)
    openxlsx::conditionalFormatting(book, name, cols = cols, rows = rows, rule = rules[i], style = merged_style)
  }
  openxlsx::saveWorkbook(book, file, overwrite = TRUE)
  invisible(file)
}
