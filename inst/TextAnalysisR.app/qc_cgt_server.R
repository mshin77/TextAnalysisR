# Qualitative analysis: project file, topic merging, labels, theme report
# Sourced inside the server function, so it shares the session's reactives.

session$allowReconnect(TRUE)

qc_project <- reactiveVal(TextAnalysisR::new_coding_project("coder1"))
qc_coder <- reactiveVal("coder1")
qc_save_status <- reactiveVal("Not saved yet")
qc_autosave_ok <- reactiveVal(FALSE)
qc_saved_this_session <- reactiveVal(FALSE)
qc_pending_file <- reactiveVal(NULL)

qc_loaded <- reactiveVal(0L)
qc_reassign_rv <- reactiveVal(TRUE)

# project file, autosave, and coder name

qc_project_dir <- getOption("TextAnalysisR.project_dir", tools::R_user_dir("TextAnalysisR", "data"))

qc_path_for <- function(coder) {
  file.path(qc_project_dir, paste0("coding-project-", gsub("[^A-Za-z0-9_-]", "_", coder), ".rds"))
}

qc_autosave_path <- reactive(qc_path_for(qc_coder()))

qc_has_work <- function(p) {
  nrow(p$rulings) + nrow(p$assignments) + nrow(p$memos) + nrow(p$holdout) + nrow(p$topic_labels) > 0
}

qc_check_saved_file <- function(coder) {
  path <- qc_path_for(coder)
  legacy <- file.path(getwd(), basename(path))
  if (!file.exists(path) && file.exists(legacy)) path <- legacy
  if (is_remote || !file.exists(path)) {
    qc_pending_file(NULL)
    qc_autosave_ok(TRUE)
    return(invisible(FALSE))
  }
  qc_autosave_ok(FALSE)
  qc_pending_file(path)
  invisible(TRUE)
}

isolate(qc_check_saved_file("coder1"))

qc_coder_typed <- debounce(reactive(trimws(input$qc_coder_name %||% "")), 800)

observeEvent(qc_coder_typed(), {
  new <- qc_coder_typed()
  old <- isolate(qc_coder())
  if (!nzchar(new) || identical(new, old)) return()
  qc_coder(new)
  p <- qc_project()
  p$coder <- new
  p$assignments$coder[p$assignments$coder == old] <- new
  p$rulings$coder[p$rulings$coder == old] <- new
  p$units_read$coder[p$units_read$coder == old] <- new
  p$positionality$coder[p$positionality$coder == old] <- new
  qc_project(p)
  qc_saved_this_session(FALSE)
  qc_check_saved_file(new)
})

output$qc_file_banner <- renderUI({
  path <- qc_pending_file()
  if (is.null(path)) return(NULL)
  saved <- tryCatch(format(file.info(path)$mtime, "%Y-%m-%d %H:%M"), error = function(e) "earlier")
  div(class = "qc-restore-banner", role = "status",
      tags$i(class = "fa fa-folder-open", `aria-hidden` = "true"),
      tags$span(class = "qc-msg-text", sprintf("Saved project for %s (%s).", qc_coder(), saved)),
      actionLink("qc_open_saved", "Open"),
      actionLink("qc_start_new", "Start new"))
})

observeEvent(input$qc_open_saved, {
  path <- qc_pending_file()
  req(path)
  qc_open(path, "the saved project")
})

observeEvent(input$qc_start_new, {
  path <- qc_pending_file()
  req(path)
  kept <- sub("\\.rds$", paste0("-", format(Sys.time(), "%Y%m%d-%H%M%S"), ".rds"), path)
  moved <- file.rename(path, kept)
  qc_pending_file(NULL)
  qc_autosave_ok(TRUE)
  showNotification(if (moved) paste("The earlier project was kept as", basename(kept))
                   else "The earlier project could not be renamed; it stays as is.",
                   type = if (moved) "message" else "warning", duration = if (moved) 5 else 7)
})

qc_project_debounced <- debounce(reactive({
  qc_autosave_ok()
  qc_project()
}), 1500)

qc_device_payload <- function(p) {
  keep <- function(d) as.list(as.data.frame(d, stringsAsFactors = FALSE))
  list(coder = p$coder, context = p$context, saved = format(Sys.time(), "%Y-%m-%dT%H:%M:%S", tz = "UTC"),
       codebook = keep(p$codebook[, setdiff(names(p$codebook), "example")]),
       assignments = keep(p$assignments[, setdiff(names(p$assignments), "rationale")]),
       memos = keep(p$memos[, setdiff(names(p$memos), "text")]),
       rulings = keep(p$rulings[, setdiff(names(p$rulings), c("own_definition", "draft_definition"))]),
       new_units = keep(p$new_units %||% list()),
       units_read = keep(p$units_read), holdout = keep(p$holdout), ai_runs = keep(p$ai_runs),
       topic_labels = keep(p$topic_labels),
       original_labels = keep(p$original_labels),
       reassign_outliers = !isFALSE(p$reassign_outliers),
       detection = p$detection,
       codebook_locked = if (is.null(p$codebook_locked)) NA else format(p$codebook_locked, "%Y-%m-%dT%H:%M:%S", tz = "UTC"))
}

observeEvent(qc_project_debounced(), {
  p <- qc_project_debounced()
  if (!qc_has_work(p) && nrow(p$codebook) == 0) return()
  session$sendCustomMessage("qcDeviceSave", qc_device_payload(p))
  if (is_remote) {
    qc_save_status(paste("Kept on this device", format(Sys.time(), "%H:%M:%S"), "· download to keep a copy"))
    return()
  }
  if (!qc_autosave_ok()) {
    qc_save_status("Not saved yet")
    return()
  }
  path <- qc_autosave_path()
  first <- !qc_saved_this_session()
  ok <- tryCatch({
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    TextAnalysisR::save_coding_project(p, path, backup = first)
    TRUE
  }, error = function(e) FALSE)
  if (ok) qc_saved_this_session(TRUE)
  qc_save_status(if (ok) paste("Saved", format(Sys.time(), "%H:%M:%S"), "to", basename(path))
                 else "Autosave failed · download the project")
}, ignoreInit = TRUE)

output$qc_save_status <- renderText(qc_save_status())

output$qc_autosave_note <- renderText({
  if (is_remote) "Work is kept on this device; download the project file to keep it."
  else paste0("Autosaves to ", basename(qc_autosave_path()), " in ", basename(dirname(qc_autosave_path())))
})

output$qc_project_download <- downloadHandler(
  filename = function() basename(qc_autosave_path()),
  content = function(file) TextAnalysisR::save_coding_project(qc_project(), file, backup = FALSE)
)

qc_load_project <- function(p) {
  qc_project(p)
  qc_coder(p$coder)
  qc_reassign_rv(!isFALSE(p$reassign_outliers))
  updateTextInput(session, "qc_coder_name", value = p$coder)
  updateCheckboxInput(session, "qc_reassign", value = qc_reassign_rv())
  qc_loaded(isolate(qc_loaded()) + 1L)
}

qc_open <- function(path, what) {
  p <- tryCatch(TextAnalysisR::read_coding_project(path), error = function(e) {
    showNotification(paste0("Could not open ", what, ": ", conditionMessage(e)), type = "error", duration = 10)
    NULL
  })
  if (is.null(p)) return()
  qc_load_project(p)
  qc_pending_file(NULL)
  qc_autosave_ok(TRUE)
  showNotification(sprintf("Opened %s of %s.", what, p$coder), type = "message", duration = 5)
}

observeEvent(input$qc_project_file, qc_open(input$qc_project_file$datapath, "the project"))

# device copy

qc_device_copy <- reactiveVal(NULL)

observeEvent(input$qc_device_copy, {
  copy <- input$qc_device_copy
  if (is.null(copy) || qc_has_work(qc_project())) return()
  qc_device_copy(copy)
}, once = TRUE)

output$qc_restore_banner <- renderUI({
  copy <- qc_device_copy()
  if (is.null(copy) || !is_remote) return(NULL)
  n <- length(copy$rulings$group %||% list()) + length(copy$assignments$unit_id %||% list()) +
    length(copy$topic_labels$topic %||% list())
  if (n == 0) return(NULL)
  div(class = "qc-restore-banner", role = "status",
      tags$i(class = "fa fa-history", `aria-hidden` = "true"),
      tags$span(class = "qc-msg-text", sprintf("Unsaved work from %s UTC (%d entries).",
              sub("T", " ", copy$saved %||% "an earlier session"), n)),
      actionLink("qc_restore_device", "Restore"),
      actionLink("qc_discard_device", "Discard"))
})

qc_coerce_like <- function(col, template) {
  if (inherits(template, "POSIXct")) {
    return(as.POSIXct(sub("Z$", "", as.character(col)), tz = "UTC",
                      tryFormats = c("%Y-%m-%dT%H:%M:%OS", "%Y-%m-%d %H:%M:%OS")))
  }
  if (is.integer(template)) return(as.integer(col))
  if (is.numeric(template)) return(as.numeric(col))
  return(as.character(col))
}

qc_from_device <- function(copy) {
  p <- TextAnalysisR::new_coding_project(copy$coder %||% "coder1", context = copy$context %||% NA_character_)
  to_tbl <- function(x, template) {
    if (is.null(x) || length(x) == 0) return(template)
    n <- max(lengths(x))
    if (n == 0) return(template)
    d <- tibble::as_tibble(lapply(x, function(col) {
      if (is.null(col)) return(rep(NA, n))
      unlist(lapply(as.list(col), function(v) if (is.null(v)) NA else v))
    }))
    shared <- intersect(names(template), names(d))
    d[shared] <- Map(qc_coerce_like, d[shared], template[shared])
    dplyr::bind_rows(template, d)
  }
  tbls <- c("codebook", "assignments", "memos", "rulings", "units_read", "holdout", "ai_runs", "topic_labels", "original_labels")
  p[tbls] <- Map(to_tbl, copy[tbls], p[tbls])
  new_units_template <- tibble::tibble(round = integer(0), group = character(0), unit_id = character(0))
  p$new_units <- to_tbl(copy$new_units, new_units_template)
  if (!is.null(copy$detection$unit_ids)) {
    p$detection <- list(unit_ids = as.character(unlist(copy$detection$unit_ids)),
                        groups = as.character(unlist(copy$detection$groups)))
  }
  p$reassign_outliers <- copy$reassign_outliers %||% TRUE
  locked <- copy$codebook_locked %||% NA
  if (!is.na(locked)) p$codebook_locked <- qc_coerce_like(locked, Sys.time())
  p
}

observeEvent(input$qc_restore_device, {
  qc_load_project(qc_from_device(qc_device_copy()))
  qc_device_copy(NULL)
  showNotification("Work restored from this device.", type = "message", duration = 5)
})

observeEvent(input$qc_discard_device, {
  qc_device_copy(NULL)
  session$sendCustomMessage("qcDeviceClear", list())
})

# texts and topics of the current model

qc_stm_units <- reactive({
  texts <- document_texts()
  ids <- names(texts)
  doc_index <- as.integer(sub("^doc", "", ids))
  row <- match(paste0("text", doc_index), names(out()$documents))
  theta <- topic_model_result()$theta[row, , drop = FALSE]
  groups0 <- as.character(max.col(theta, ties.method = "first"))
  groups0[is.na(row)] <- "0"
  theta[is.na(row), ] <- 1 / ncol(theta)
  base::colnames(theta) <- paste0("g", seq_len(ncol(theta)))
  clean <- gsub("\r\n?", "\n", unname(as.character(texts)))
  list(ids = ids, texts = stats::setNames(clean, ids), emb = theta, groups0 = groups0)
})

qc_units <- reactive({
  model <- topic_model_result()
  if (!is.null(model) && identical(topic_model_type(), "stm")) return(qc_stm_units())
  emb <- model$embeddings %||% embeddings_cache$embeddings
  if (is.null(model) || is.null(model$topic_assignments) || is.null(emb)) return(NULL)
  texts <- analysis_texts()
  if (length(texts) != nrow(emb) || length(texts) != length(model$topic_assignments)) return(NULL)
  ids <- names(texts) %||% paste0("u", seq_along(texts))
  clean <- gsub("\r\n?", "\n", unname(as.character(texts)))
  list(ids = as.character(ids), texts = stats::setNames(clean, ids),
       emb = emb, groups0 = as.character(model$cluster_assignments %||% model$topic_assignments))
})

# source line in the sidebar

qc_tag <- function(label, kind) tags$span(class = paste("qc-tag", kind), label)
qc_src_row <- function(key, ...) div(class = "qc-route-item", tags$span(class = "qc-route-key", key), ...)

# topic label table

qc_labels_llm <- reactiveVal(NULL)
qc_labels_rv <- reactiveVal(NULL)
qc_labels_version <- reactiveVal(0L)
qc_labels_confirm_rv <- reactiveVal(NULL)

qc_merges_rv <- reactiveVal(list(model = "", loaded = -1L, groups = list()))
qc_merge_pending <- reactiveVal(NULL)
qc_labels_seen <- list(model = "", loaded = 0L)
qc_labels_earlier <- NULL
qc_labels_owned <- TRUE

qc_top_words <- function(texts, topics, stop_words) {
  words <- TextAnalysisR::top_topic_words(TextAnalysisR::score_topic_words(texts, topics, stop_words = stop_words))
  vapply(words, function(x) paste(sprintf("%s (%.3f)", names(x), x), collapse = ", "), character(1))
}

qc_frex_words <- function(word_scores, word_counts, vocab) {
  top <- if (nrow(word_scores) == 1) matrix(order(-word_scores[1, ])) else stm::calcfrex(log(word_scores), wordcounts = word_counts)
  stats::setNames(apply(top[1:10, , drop = FALSE], 2, function(i) toString(vocab[i])), rownames(word_scores))
}

qc_topic_inputs <- reactive({
  model <- topic_model_result()
  is_stm <- identical(topic_model_type(), "stm")
  u <- if (is_stm) qc_stm_units() else qc_units()
  if (is.null(model) || is.null(u)) return(NULL)
  assigned <- if (is_stm) u$groups0 else as.character(model$topic_assignments)
  clustered <- if (is_stm) u$groups0 else as.character(model$cluster_assignments %||% model$topic_assignments)
  topics <- dplyr::na_if(paste0("g", assigned), "g0")
  if (is_stm) return(qc_stm_inputs(u, model, topics))
  model_name <- if (!is.null(model$bertopic_model)) "BERTopic"
                else if (identical(model$method, "embedding_clustering")) "Specified" else "Emerged (R)"
  keywords <- model$topic_keywords
  scores <- model$topic_keyword_scores[names(keywords)]
  word_tab <- tibble::tibble(topic = paste0("g", rep(names(keywords), lengths(keywords))),
                             word = unlist(keywords),
                             score = unlist(scores) %||% NA_real_)
  word_tab$word <- dplyr::if_else(is.na(word_tab$score), word_tab$word, sprintf("%s (%.3f)", word_tab$word, word_tab$score))
  top_words <- tibble::deframe(dplyr::summarize(word_tab, words = paste(word, collapse = ", "), .by = topic))
  topic_names <- unique(topics[!is.na(topics)])
  topic_names <- topic_names[order(as.numeric(sub("^g", "", topic_names)))]
  core <- clustered != "0" & !is.na(topics)
  stop_words <- if (is.null(model$bertopic_model)) quanteda::stopwords("en") else "english"
  shown_topics <- if (qc_reassign_rv()) topics else replace(topics, !core, NA)
  shown_words <- if (identical(shown_topics, topics)) top_words else qc_top_words(u$texts, shown_topics, stop_words)
  list(model = rlang::hash(list(u$ids, unname(u$texts), topics)), topic_names = topic_names,
       members = stats::setNames(topic_names, topic_names),
       stop_words = stop_words, can_reassign = any(!core & !is.na(topics)),
       model_sizes = table(topics), model_words = top_words,
       ids = u$ids, texts = u$texts, vectors = u$emb, topics = stats::setNames(shown_topics, u$ids),
       core = core, top_words = shown_words,
       documents = sub("\\..*$", "", u$ids), model_name = model_name)
})

qc_stm_inputs <- function(u, model, topics) {
  word_scores <- exp(model$beta$logbeta[[1]])
  dimnames(word_scores) <- list(base::colnames(u$emb), model$vocab)
  word_counts <- model$settings$dim$wcounts$x
  top_words <- qc_frex_words(word_scores, word_counts, model$vocab)
  document_words <- vapply(out()$documents, function(document) sum(document[2, ]), numeric(1))
  topic_names <- intersect(base::colnames(u$emb), topics)
  list(model = rlang::hash(list(u$ids, unname(u$texts), topics)), topic_names = topic_names,
       members = stats::setNames(topic_names, topic_names), can_reassign = FALSE,
       model_sizes = table(topics), model_words = top_words,
       ids = u$ids, texts = u$texts, vectors = u$emb, topics = stats::setNames(topics, u$ids),
       shares = u$emb[cbind(seq_along(topics), match(topics, base::colnames(u$emb)))],
       word_scores = word_scores, word_counts = word_counts, topic_weights = colSums(model$theta * document_words),
       core = !is.na(topics), top_words = top_words,
       documents = sub("\\..*$", "", u$ids), model_name = "STM")
}

qc_merge_topics <- function(inp, groups) {
  if (length(groups) == 0) return(inp)
  first <- vapply(groups, function(group) group[1], character(1))
  merged <- stats::setNames(rep(first, lengths(groups)), unlist(groups))
  inp$members[first] <- vapply(groups, paste, character(1), collapse = ", ")
  if (inp$model_name == "STM") {
    group <- dplyr::coalesce(unname(merged[rownames(inp$word_scores)]), rownames(inp$word_scores))
    weights <- rowsum(inp$topic_weights, group, reorder = FALSE)[, 1]
    inp$word_scores <- rowsum(inp$word_scores * inp$topic_weights, group, reorder = FALSE) / weights
    inp$topic_weights <- weights
    inp$vectors <- t(rowsum(t(inp$vectors), group, reorder = FALSE))
    topics <- base::colnames(inp$vectors)[max.col(inp$vectors, ties.method = "first")]
    inp$topics <- stats::setNames(replace(topics, is.na(inp$topics), NA), inp$ids)
    inp$shares <- inp$vectors[cbind(seq_along(topics), match(topics, base::colnames(inp$vectors)))]
    inp$top_words <- qc_frex_words(inp$word_scores, inp$word_counts, base::colnames(inp$word_scores))
    return(inp)
  }
  topics <- dplyr::coalesce(unname(merged[inp$topics]), unname(inp$topics))
  inp$topics <- stats::setNames(topics, inp$ids)
  inp$top_words <- qc_top_words(inp$texts, topics, inp$stop_words)
  inp
}

qc_labels_key <- function(tab) sort(paste(tab$topic, tab$sentences, tab$top_words))

qc_inputs_key <- function(inp) {
  counts <- table(inp$topics)
  sort(paste(names(counts), as.integer(counts), inp$top_words[names(counts)]))
}

qc_saved_groups <- function(saved, inp) {
  groups <- strsplit(dplyr::coalesce(saved$topics, saved$topic), ", ", fixed = TRUE)
  if (nrow(saved) == 0 || !all(unlist(groups) %in% inp$topic_names)) return(NULL)
  groups <- groups[lengths(groups) > 1]
  if (identical(qc_labels_key(saved), qc_inputs_key(qc_merge_topics(inp, groups)))) groups else NULL
}

qc_merges <- reactive({
  inp <- qc_topic_inputs()
  if (is.null(inp)) return(list())
  loaded <- qc_loaded()
  current <- qc_merges_rv()
  same_model <- identical(current$model, inp$model)
  if (same_model && identical(current$loaded, loaded)) return(current$groups)
  qc_saved_groups(isolate(qc_project())$topic_labels, inp) %||% (if (same_model) current$groups) %||% list()
})

qc_label_inputs <- reactive({
  inp <- qc_topic_inputs()
  if (is.null(inp)) return(NULL)
  qc_merge_topics(inp, qc_merges())
})

qc_labels_coded <- function(tab) {
  any(nzchar(dplyr::coalesce(c(tab$custom_label, tab$coder2_check, tab$coder2_note), ""))) ||
    any(grepl(",", tab$topics, fixed = TRUE))
}

qc_final_labels <- function(tab) {
  dplyr::if_else(nzchar(tab$custom_label), tab$custom_label, dplyr::coalesce(tab$llm_label, ""))
}

output$has_qc_labels <- reactive(!is.null(qc_label_inputs()))
outputOptions(output, "has_qc_labels", suspendWhenHidden = FALSE)

observe({
  inp <- qc_label_inputs()
  req(inp)
  same_model <- identical(qc_labels_seen$model, inp$model)
  newly_loaded <- !identical(qc_labels_seen$loaded, qc_loaded())
  fresh <- TextAnalysisR::topic_label_table(inp$texts, inp$topics, inp$vectors, core = inp$core,
                                            labels = if (same_model) qc_labels_llm(), top_words = inp$top_words,
                                            participants = inp$documents, n_examples = 10,
                                            shares = inp$shares)
  fresh <- fresh[order(as.numeric(sub("^g", "", fresh$topic))), ]
  names(fresh)[names(fresh) == "participants"] <- "documents"
  fresh$topics <- unname(inp$members[fresh$topic])
  old <- if (same_model) isolate(qc_labels_rv())
  if (!same_model || newly_loaded) {
    saved <- isolate(qc_project())$topic_labels
    saved_fits <- identical(qc_labels_key(saved), qc_labels_key(fresh))
    qc_labels_owned <<- saved_fits || !qc_labels_coded(saved)
    if (!qc_labels_owned) {
      showNotification("Saved labels belong to another topic model; labeling this one replaces them.",
                       type = "warning", duration = 7)
    }
    if (saved_fits) {
      old <- saved
      old$topics <- dplyr::coalesce(old$topics, old$topic)
    }
    qc_labels_earlier <<- NULL
    if (!same_model || saved_fits) {
      qc_labels_llm(NULL)
      fresh$llm_label <- NA_character_
      fresh$llm_definition <- NA_character_
    }
  }
  qc_labels_seen <<- list(model = inp$model, loaded = qc_loaded())
  old <- as.data.frame(dplyr::bind_rows(old, qc_labels_earlier))
  row <- match(fresh$topics, old$topics)
  fresh$llm_label <- dplyr::coalesce(fresh$llm_label, old$llm_label[row])
  fresh$llm_definition <- dplyr::coalesce(fresh$llm_definition, old$llm_definition[row])
  original <- isolate(qc_original_labels())
  unmerged <- match(fresh$topics, original$topic)
  fresh$llm_label <- dplyr::coalesce(fresh$llm_label, original$llm_label[unmerged])
  fresh$llm_definition <- dplyr::coalesce(fresh$llm_definition, original$llm_definition[unmerged])
  fresh$custom_label <- dplyr::coalesce(old$custom_label[row], "")
  fresh$coder2_check <- dplyr::coalesce(old$coder2_check[row], "")
  fresh$coder2_note <- dplyr::coalesce(old$coder2_note[row], "")
  qc_labels_rv(fresh)
  qc_labels_confirm_rv(NULL)
  qc_labels_version(isolate(qc_labels_version()) + 1L)
})

qc_word_scores <- function(inp, topics) {
  if (inp$model_name == "STM") return(inp$word_scores[rownames(inp$word_scores) %in% topics, , drop = FALSE])
  TextAnalysisR::score_topic_words(inp$texts, topics, stop_words = inp$stop_words)
}

qc_text_unit <- reactive({
  if (identical(topic_model_type(), "stm")) return("Text")
  c(sentence = "Sentence", paragraph = "Paragraph", document = "Text")[[input$analysis_unit %||% "sentence"]]
})

qc_original_labels <- reactive({
  inp <- qc_topic_inputs()
  req(inp)
  saved <- qc_project()$original_labels
  sentences <- as.integer(inp$model_sizes[inp$topic_names])
  row <- match(paste(inp$topic_names, sentences, inp$model_words[inp$topic_names]),
               paste(saved$topic, saved$sentences, saved$top_words))
  tibble::tibble(topic = inp$topic_names, sentences = sentences, llm_label = saved$llm_label[row],
                 llm_definition = saved$llm_definition[row])
})

qc_step_topics <- function(step) {
  inp <- qc_topic_inputs()
  req(inp)
  first <- replace(inp$topics, !inp$core, NA)
  if (step == "first") return(first)
  if (step == "reassigned") return(if (sum(is.na(inp$topics)) < sum(is.na(first))) inp$topics)
  if (length(qc_merges())) qc_label_inputs()$topics
}

qc_step_view <- function(step) {
  renderUI({
    topics <- qc_step_topics(step)
    if (is.null(topics)) return(NULL)
    n_topics <- dplyr::n_distinct(topics, na.rm = TRUE)
    tree <- if (n_topics < 2) tags$p(class = "qc-tip", "One topic has no tree.")
            else plotly::plotlyOutput(paste0("qc_", step, "_tree"), height = max(320, 120 + 29 * n_topics), width = "100%")
    tagList(tree,
            DT::dataTableOutput(paste0("qc_", step, "_table")))
  })
}

qc_step_tree <- function(step, title) {
  plotly::renderPlotly({
    topics <- qc_step_topics(step)
    req(dplyr::n_distinct(topics, na.rm = TRUE) > 1)
    inp <- if (step == "merged") qc_label_inputs() else qc_topic_inputs()
    scores <- qc_word_scores(inp, topics)
    TextAnalysisR::plot_topic_hierarchy(scores, sizes = table(topics), unit = tolower(paste0(qc_text_unit(), "s")),
                                        top_words = if (inp$model_name == "STM") inp$top_words,
                                        vectors = if (inp$model_name != "STM") inp$vectors, topics = topics,
                                        title = sprintf("%s: %d Topics, %d %ss, %d Outliers", title, nrow(scores),
                                                        sum(!is.na(topics)), qc_text_unit(), sum(is.na(topics))))
  })
}

qc_step_table <- function(step, title) {
  DT::renderDataTable({
    topics <- qc_step_topics(step)
    req(topics)
    sizes <- table(topics)
    names_shown <- names(sizes)[order(as.numeric(sub("^g", "", names(sizes))))]
    known <- if (step == "merged") qc_labels_rv() else qc_original_labels()
    shown <- tibble::tibble(Topic = names_shown,
                            Includes = unname(qc_label_inputs()$members[names_shown]),
                            `LLM Label` = known$llm_label[match(names_shown, known$topic)],
                            Sentences = as.integer(sizes[names_shown]),
                            Added = Sentences - as.integer(table(qc_step_topics("first"))[names_shown]))
    outliers <- tibble::tibble(Topic = "Outliers", Sentences = sum(is.na(topics)))
    shown <- dplyr::bind_rows(shown, outliers[outliers$Sentences > 0, ])
    shown <- shown[c("Topic", if (step == "merged") "Includes", "LLM Label", "Sentences", if (step == "reassigned") "Added")]
    names(shown)[names(shown) == "Sentences"] <- paste0(qc_text_unit(), "s")
    caption <- paste(title, if (all(is.na(shown$`LLM Label`))) "(No LLM Labels Yet)" else "With LLM Labels")
    DT::datatable(shown, rownames = FALSE, selection = "none", caption = caption,
                  options = list(pageLength = 5, dom = "tip", scrollX = TRUE))
  }, server = FALSE)
}

output$qc_first_step <- qc_step_view("first")
output$qc_first_tree <- qc_step_tree("first", "First Topics")
output$qc_first_table <- qc_step_table("first", "First Topics")
output$qc_reassigned_step <- qc_step_view("reassigned")
output$qc_reassigned_tree <- qc_step_tree("reassigned", "Topics After Reassigning Outliers")
output$qc_reassigned_table <- qc_step_table("reassigned", "Topics After Reassigning Outliers")
output$qc_merged_step <- qc_step_view("merged")
output$qc_merged_tree <- qc_step_tree("merged", "Topics After Merging")
output$qc_merged_table <- qc_step_table("merged", "Topics After Merging")

output$has_qc_outliers <- reactive(isTRUE(qc_topic_inputs()$can_reassign))
outputOptions(output, "has_qc_outliers", suspendWhenHidden = FALSE)

output$qc_reassign_tip <- renderUI({
  inp <- qc_topic_inputs()
  if (is.null(inp) || inp$can_reassign) return(NULL)
  tags$p(class = "qc-tip",
         if (inp$model_name == "STM") "STM gives each text a topic, so there are no outliers to reassign."
         else if (all(inp$core)) "This model has no outliers."
         else "To reassign outliers, tick Reassign outliers in Topic Modeling and run the model again.")
})

observeEvent(input$qc_reassign, {
  if (identical(input$qc_reassign, qc_reassign_rv())) return()
  p <- qc_project()
  p$reassign_outliers <- input$qc_reassign
  qc_project(p)
  qc_reassign_rv(input$qc_reassign)
})

output$qc_reassign_code <- renderUI({
  inp <- qc_topic_inputs()
  req(inp)
  tags$pre(paste("reassign_outliers <-", inp$can_reassign && qc_reassign_rv()))
})

output$qc_compare_selects <- renderUI({
  inp <- qc_topic_inputs()
  req(inp)
  topics <- inp$topic_names
  words <- if (inp$model_name == "STM") strsplit(inp$top_words, ", ", fixed = TRUE)
           else lapply(TextAnalysisR::top_topic_words(qc_word_scores(inp, inp$topics), n = 3), names)
  labels <- paste0(topics, ": ", vapply(words[topics], function(x) toString(x[1:3]), character(1)))
  choices <- stats::setNames(topics, labels)
  fluidRow(
    column(6, selectInput("qc_compare_first", "First topic", choices = choices, selected = topics[1], width = "100%")),
    column(6, selectInput("qc_compare_second", "Second topic", choices = choices,
                          selected = topics[min(2, length(topics))], width = "100%"))
  )
})

qc_topic_texts <- function(topic) {
  inp <- qc_topic_inputs()
  req(inp, topic %in% inp$topic_names)
  rows <- which(inp$topics == topic)
  vectors <- inp$vectors[rows, , drop = FALSE] / sqrt(rowSums(inp$vectors[rows, , drop = FALSE]^2))
  fit <- inp$shares[rows] %||% drop(vectors %*% colSums(vectors))
  texts <- unname(inp$texts[rows])[order(-fit)]
  div(class = "qc-compare-box",
      tags$p(class = "qc-tip", sprintf("%s: %d %s", topic, length(rows), tolower(paste0(qc_text_unit(), "s")))),
      div(class = "qc-compare-texts", tabindex = "0", role = "region", `aria-label` = paste("Texts in", topic),
          tags$ol(class = "qc-units", lapply(texts, tags$li))))
}

output$qc_compare_first_texts <- renderUI(qc_topic_texts(req(input$qc_compare_first)))
output$qc_compare_second_texts <- renderUI(qc_topic_texts(req(input$qc_compare_second)))

qc_topic_group <- function(topic) {
  groups <- qc_merges()
  found <- Filter(function(group) topic %in% group, groups)
  if (length(found)) found[[1]] else topic
}

qc_set_merges <- function(groups) {
  tab <- qc_labels_rv()
  kept <- c("topics", "llm_label", "llm_definition", "custom_label", "coder2_check", "coder2_note")
  qc_labels_earlier <<- dplyr::distinct(dplyr::bind_rows(tab[kept], qc_labels_earlier), topics, .keep_all = TRUE)
  qc_labels_llm(NULL)
  qc_merges_rv(list(model = qc_topic_inputs()$model, loaded = qc_loaded(), groups = groups))
}

qc_keep_label <- function(group, label) {
  members <- paste(group, collapse = ", ")
  kept <- dplyr::bind_rows(qc_labels_earlier, tibble::tibble(topics = members))
  kept <- dplyr::distinct(kept, topics, .keep_all = TRUE)
  kept$custom_label[kept$topics == members] <- label
  qc_labels_earlier <<- kept
}

qc_apply_merge <- function(first, second) {
  merged <- c(first, second)
  others <- Filter(function(group) !any(group %in% merged), qc_merges())
  tab <- qc_labels_rv()
  typed <- tab$custom_label[match(c(first[1], second[1]), tab$topic)]
  typed <- c(typed[nzchar(typed)], "")[1]
  qc_set_merges(c(others, list(merged)))
  qc_labels_earlier <<- dplyr::filter(qc_labels_earlier, topics != paste(merged, collapse = ", "))
  qc_keep_label(merged, typed)
  showNotification(sprintf("%s is now part of %s.", paste(second, collapse = ", "), first[1]),
                   type = "message", duration = 5)
}

observeEvent(input$qc_merge_topics, {
  req(input$qc_compare_first, input$qc_compare_second)
  first <- qc_topic_group(input$qc_compare_first)
  second <- qc_topic_group(input$qc_compare_second)
  if (identical(first, second)) {
    same <- identical(input$qc_compare_first, input$qc_compare_second)
    showNotification(if (same) "Choose two different topics." else "These topics are already merged.",
                     type = "warning", duration = 7)
    return()
  }
  tab <- qc_labels_rv()
  rows <- tab[match(c(first[1], second[1]), tab$topic), ]
  if (!any(nzchar(c(qc_final_labels(rows), rows$coder2_check, rows$coder2_note)))) return(qc_apply_merge(first, second))
  qc_merge_pending(list(first = first, second = second))
  two_typed <- all(nzchar(rows$custom_label)) && rows$custom_label[1] != rows$custom_label[2]
  showModal(modalDialog(
    sprintf("Merge %s into %s? This clears their Coder 2 checks and keeps the Final Label%s and the original LLM labels.",
            paste(second, collapse = ", "), first[1], if (two_typed) paste(" of", first[1]) else ""),
    footer = tagList(modalButton("Cancel"), actionButton("qc_merge_confirm", "Merge", class = "btn-primary"))))
})

observeEvent(input$qc_merge_confirm, {
  removeModal()
  pending <- qc_merge_pending()
  req(pending)
  qc_merge_pending(NULL)
  qc_apply_merge(pending$first, pending$second)
})

output$qc_merged_list <- renderUI({
  groups <- qc_merges()
  group_text <- vapply(groups, function(group) sprintf("c(%s)", paste0('"', group, '"', collapse = ", ")), character(1))
  merge_code <- tags$pre(sprintf("topics_to_merge <- list(%s)", paste(group_text, collapse = ", ")))
  if (length(groups) == 0) {
    return(tagList(merge_code, tags$p(class = "qc-tip", "Nothing merged. You can go on without merging.")))
  }
  first <- rep(vapply(groups, function(group) group[1], character(1)), lengths(groups))
  topic <- unlist(groups)
  stm_tip <- if (qc_topic_inputs()$model_name == "STM") {
    tags$p(class = "qc-tip", "STM adds the shares of merged topics, so some texts can move to the merged topic.")
  }
  tagList(merge_code, stm_tip, Map(function(topic, first) {
    div(class = "qc-merged-row",
        tags$span(sprintf("%s is part of %s", topic, first)),
        tags$button(type = "button", class = "btn btn-default btn-sm", `aria-label` = paste("Undo merging", topic),
                    onclick = sprintf("Shiny.setInputValue('qc_merge_undo', '%s', {priority: 'event'})", topic), "Undo"))
  }, topic[topic != first], first[topic != first]))
})

observeEvent(input$qc_merge_undo, {
  left <- setdiff(qc_topic_group(input$qc_merge_undo), input$qc_merge_undo)
  tab <- qc_labels_rv()
  typed <- tab$custom_label[match(left[1], tab$topic)]
  groups <- lapply(qc_merges(), setdiff, input$qc_merge_undo)
  qc_set_merges(groups[lengths(groups) > 1])
  undone <- qc_labels_earlier$custom_label[match(input$qc_merge_undo, qc_labels_earlier$topics)]
  if (nzchar(typed) && !identical(typed, undone)) qc_keep_label(left, typed)
  showNotification(sprintf("%s is its own topic again.", input$qc_merge_undo), type = "message", duration = 5)
})

output$qc_texts_download <- downloadHandler(
  filename = function() "topic-texts.xlsx",
  content = function(file) {
    inp <- qc_topic_inputs()
    groups <- qc_merges()
    tab <- qc_labels_rv()
    first <- rep(vapply(groups, function(group) group[1], character(1)), lengths(groups))
    merged <- if (length(groups)) replace(stats::setNames(inp$topic_names, inp$topic_names), unlist(groups), first)
    labels <- stats::setNames(dplyr::na_if(qc_final_labels(tab), ""), tab$topic)
    TextAnalysisR::write_sentence_workbook(inp$texts, inp$topics, inp$vectors, file,
                                           merged = merged %||% character(0), labels = labels,
                                           llm_labels = tibble::deframe(qc_original_labels()[c("topic", "llm_label")]),
                                           sources = inp$documents, unit = qc_text_unit(),
                                           stop_words = inp$stop_words, shares = inp$shares,
                                           word_scores = if (inp$model_name == "STM") qc_word_scores(inp, inp$topics),
                                           top_words = if (inp$model_name == "STM") inp$top_words,
                                           merged_topics = if (length(groups)) qc_label_inputs()$topics)
  }
)

output$qc_labels_source <- renderUI({
  inp <- qc_label_inputs()
  tab <- qc_labels_rv()
  if (is.null(inp) || is.null(tab)) return(div(class = "qc-route", qc_src_row("Model", qc_tag("None", "qc-tag-plain"))))
  div(class = "qc-route",
      qc_src_row("Model", qc_tag(inp$model_name, "qc-tag-topic"),
                 sprintf("%d topics, %d units", nrow(tab), length(inp$ids))))
})

observeEvent(input$qc_labels_suggest, {
  inp <- qc_label_inputs()
  req(inp)
  provider <- input$qc_provider %||% "openai"
  model <- switch(provider, openai = input$qc_openai_model, gemini = input$qc_gemini_model, NULL)
  if (!gate_rate_limit("Topic Labels")) return()
  api_key <- get_api_key(provider, input[[paste0("qc_", provider, "_api_key")]])
  if (!check_api_key(api_key, provider, "Topic Labels")) return()
  spend_ai_call("Topic Labels", provider, model)
  context <- trimws(input$qc_labels_context %||% "")
  core_topics <- dplyr::if_else(inp$core, inp$topics, NA_character_)
  TextAnalysisR:::show_loading_notification("Suggesting topic labels...", id = "qcTopicLabels")
  merged <- unlist(qc_merges())
  original <- qc_original_labels()
  kept <- original[length(merged) > 0 & !is.na(original$llm_label) & !original$topic %in% merged, ]
  labels <- tryCatch({
    evidence <- TextAnalysisR::group_evidence(inp$vectors, core_topics, unit_ids = inp$ids, seed = 2026)
    TextAnalysisR::suggest_group_labels(evidence[!evidence$group %in% kept$topic, ], core_topics, inp$texts,
                                        context = if (nzchar(context)) context else NULL,
                                        provider = provider, model = if (nzchar(model %||% "")) model else NULL,
                                        api_key = api_key, seed = 2026)
  }, error = function(e) {
    showNotification(paste("Topic labels error:", conditionMessage(e)), type = "error", duration = 10)
    NULL
  })
  TextAnalysisR:::remove_notification_by_id("qcTopicLabels")
  req(labels)
  qc_labels_llm(dplyr::bind_rows(labels, tibble::tibble(group = kept$topic, label = kept$llm_label,
                                                         definition = kept$llm_definition)))
  showNotification("Labels suggested.", type = "message", duration = 5)
})

qc_labels_columns <- c("topic", "topics", "llm_label", "custom_label", "sentences", "percent", "documents", "top_words",
                       "coder2_check", "coder2_note")

output$qc_labels_table <- DT::renderDataTable({
  qc_labels_version()
  tab <- isolate(qc_labels_rv())
  req(tab)
  check_select <- DT::JS(
    "function(data, type, row, meta) {",
    "  if (type !== 'display') return data;",
    "  var options = ['', 'agree', 'revise'].map(function(value) {",
    "    var selected = value === data ? ' selected' : '';",
    "    return '<option value=\"' + value + '\"' + selected + '>' + value + '</option>';",
    "  }).join('');",
    "  return '<select class=\"qc-check-select\" aria-label=\"coder2_check\" data-topic=\"' + row[0] + '\">' +",
    "    options + '</select>';",
    "}"
  )
  check_change <- DT::JS(
    "$(table.table().body()).on('mousedown', 'tr.selected', function(e) { e.stopPropagation(); });",
    "table.on('change', 'select.qc-check-select', function() {",
    "  table.cell($(this).closest('td')).data(this.value);",
    "  Shiny.setInputValue('qc_labels_check_cell', {topic: $(this).data('topic'), value: this.value},",
    "                      {priority: 'event'});",
    "});"
  )
  DT::datatable(tab[, qc_labels_columns],
                rownames = FALSE, selection = list(mode = "single", selected = 1),
                colnames = c("Topic", "Includes", "LLM Label", "Final Label", paste0(qc_text_unit(), "s"),
                             sprintf("%% of %ss", tolower(qc_text_unit())), "Documents", "Top words",
                             "Coder 2 Check", "Coder 2 Note"),
                caption = tags$caption("Topics With LLM and Final Labels. ",
                                       "Double-click Final Label or Coder 2 Note to edit, then press Enter. ",
                                       "For revise, write the suggested label and why in Coder 2 Note."),
                editable = list(target = "cell", disable = list(columns = c(0, 1, 2, 4:8))),
                callback = check_change,
                extensions = "Buttons",
                options = list(pageLength = 5, dom = "Bfrtip", scrollX = TRUE,
                               buttons = c("copy", "csv", "excel", "pdf", "print"),
                               columnDefs = list(list(targets = 1, visible = length(isolate(qc_merges())) > 0),
                                                 list(targets = 7, className = "qc-top-words"),
                                                 list(targets = 8, render = check_select),
                                                 list(targets = c(8, 9), orderable = FALSE)))) %>%
    DT::formatRound("percent", 2)
}, server = FALSE)

observeEvent(qc_labels_rv(), {
  tab <- qc_labels_rv()
  p <- isolate(qc_project())
  inp <- isolate(qc_topic_inputs())
  if (!qc_labels_owned && !qc_labels_coded(tab)) return()
  qc_labels_owned <<- TRUE
  if (nrow(p$topic_labels) == 0 && !qc_labels_coded(tab) && all(is.na(tab$llm_label))) return()
  labels <- tibble::tibble(topic = tab$topic, topics = tab$topics, sentences = as.integer(tab$sentences), top_words = tab$top_words,
                           llm_label = tab$llm_label, llm_definition = tab$llm_definition,
                           custom_label = tab$custom_label, coder2_check = tab$coder2_check,
                           coder2_note = tab$coder2_note)
  original <- if (any(grepl(",", labels$topics, fixed = TRUE)) || all(is.na(labels$llm_label))) p$original_labels
              else dplyr::mutate(labels[c("topic", "sentences", "top_words", "llm_label", "llm_definition")],
                                 sentences = as.integer(inp$model_sizes[topic]), top_words = unname(inp$model_words[topic]))
  if (identical(labels, p$topic_labels) && identical(original, p$original_labels)) return()
  p$topic_labels <- labels
  p$original_labels <- original
  qc_project(p)
})

observeEvent(input$qc_labels_table_cell_edit, {
  edit <- input$qc_labels_table_cell_edit
  req(edit$row, edit$col)
  tab <- qc_labels_rv()
  column <- qc_labels_columns[edit$col + 1]
  tab[[column]][edit$row] <- trimws(edit$value)
  qc_labels_rv(tab)
  qc_labels_confirm_rv(NULL)
})

observeEvent(input$qc_labels_check_cell, {
  tab <- qc_labels_rv()
  tab$coder2_check[tab$topic == input$qc_labels_check_cell$topic] <- input$qc_labels_check_cell$value
  qc_labels_rv(tab)
  qc_labels_confirm_rv(NULL)
})

qc_labels_row <- reactive(input$qc_labels_table_rows_selected %||% 1L)

output$qc_labels_editor <- renderUI({
  qc_labels_version()
  i <- qc_labels_row()
  tab <- isolate(qc_labels_rv())
  req(tab, i <= nrow(tab))
  examples <- unlist(tab[i, grep("^sentence_", names(tab))])
  div(
    class = "qc-label-editor",
    tags$h4(sprintf("%s: %d %s", tab$topic[i], tab$sentences[i], tolower(paste0(qc_text_unit(), "s")))),
    tags$p(class = "qc-tip", tags$strong("Top words: "), tab$top_words[i]),
    tags$ol(class = "qc-units", lapply(examples[!is.na(examples)], tags$li))
  )
})

output$qc_labels_agreement <- renderUI({
  tab <- qc_labels_rv()
  req(tab)
  checked <- tab$coder2_check %in% c("agree", "revise")
  if (!any(nzchar(qc_final_labels(tab)))) return(tags$p(class = "qc-tip", "Suggest labels, upload a coded file, or type a Final Label for each topic."))
  labeled <- nzchar(tab$custom_label)
  theme_label <- dplyr::if_else(labeled, tab$custom_label, tab$llm_label)
  tags$p(class = "qc-tip",
         sprintf("Coder 1 labeled %d of %d topics. %s %d themes.",
                 sum(labeled), nrow(tab),
                 if (any(checked)) sprintf("Coder 2 agreed with %d of %d checked labels.",
                                           sum(tab$coder2_check == "agree"), sum(checked))
                 else "Coder 2 has not checked labels.",
                 length(unique(theme_label[!is.na(theme_label) & nzchar(theme_label)]))))
})

output$qc_labels_download <- downloadHandler(
  filename = function() "topic-labels.xlsx",
  content = function(file) {
    tab <- dplyr::relocate(qc_labels_rv(), topics, .after = topic)
    if (length(qc_merges()) == 0) tab$topics <- NULL
    TextAnalysisR::write_label_workbook(tab, file)
  }
)

observeEvent(input$qc_labels_upload, {
  tab <- qc_labels_rv()
  req(tab)
  path <- input$qc_labels_upload$datapath
  sheet <- if ("topics" %in% readxl::excel_sheets(path)) "topics" else 1
  coded <- readxl::read_excel(path, sheet = sheet, col_types = "text")
  needed <- c("topic", "sentences", "custom_label", "coder2_check", "coder2_note")
  if (!all(needed %in% names(coded))) {
    showNotification("The file needs topic, sentences, custom_label, coder2_check and coder2_note columns.",
                     type = "error", duration = 10)
    return()
  }
  id <- if ("topics" %in% names(coded)) "topics" else "topic"
  row <- match(paste(tab[[id]], tab$sentences), paste(coded[[id]], coded$sentences))
  if (all(is.na(row))) {
    showNotification("No topic in the file matches these topics.", type = "error", duration = 10)
    return()
  }
  tab$llm_label <- dplyr::coalesce(tab$llm_label, coded$llm_label[row])
  tab$llm_definition <- dplyr::coalesce(tab$llm_definition, coded$llm_definition[row])
  tab$custom_label <- dplyr::coalesce(coded$custom_label[row], tab$custom_label)
  tab$coder2_check <- dplyr::coalesce(coded$coder2_check[row], "")
  tab$coder2_note <- dplyr::coalesce(coded$coder2_note[row], "")
  qc_labels_llm(tibble::tibble(group = tab$topic, label = tab$llm_label, definition = tab$llm_definition))
  qc_labels_rv(tab)
  qc_labels_confirm_rv(NULL)
  qc_labels_version(qc_labels_version() + 1L)
  all_loaded <- all(!is.na(coded$topic) & seq_len(nrow(coded)) %in% row)
  showNotification(sprintf("Labels loaded for %d of %d topics%s.", sum(!is.na(row)), nrow(tab),
                           if (all_loaded) "" else "; the other rows do not match these topics"),
                   type = if (all_loaded) "message" else "warning", duration = if (all_loaded) 5 else 7)
})

qc_confirm_themes <- function(features, theme) {
  tryCatch(
    TextAnalysisR::validate_categories(features, theme, method = "glmnet", folds = 5, seed = 123),
    error = function(e) {
      showNotification(conditionMessage(e), type = "error", duration = 10)
      NULL
    })
}

qc_confirm_row <- function(result, texts_used) {
  actual <- result$predictions$actual
  theme_levels <- sort(unique(actual))
  theme_kappa <- psych::cohen.kappa(cbind(match(actual, theme_levels),
                                          match(result$predictions$predicted, theme_levels)))
  kappa_ci <- theme_kappa$confid["unweighted kappa", c("lower", "upper")]
  data.frame(Used = texts_used, Texts = result$overall$n_documents, Themes = result$overall$n_categories,
             Folds = result$overall$folds, Accuracy = result$overall$accuracy,
             `Majority-class accuracy` = max(table(actual)) / result$overall$n_documents,
             `Macro F1` = result$overall$macro_f1, `Cohen's κ` = theme_kappa$kappa,
             `κ 95% CI` = sprintf("[%.2f; %.2f]", kappa_ci[1], kappa_ci[2]), check.names = FALSE)
}

observeEvent(input$qc_labels_confirm, {
  inp <- qc_label_inputs()
  tab <- qc_labels_rv()
  req(inp, tab)
  labeled <- nzchar(tab$custom_label)
  theme_label <- dplyr::if_else(labeled, tab$custom_label, tab$llm_label)
  theme <- theme_label[match(inp$topics, tab$topic)]
  keep <- !is.na(theme) & nzchar(theme)
  if (length(unique(theme[keep])) < 2) {
    showNotification("Give at least two topics a Final Label first.", type = "warning", duration = 7)
    return()
  }
  features <- TextAnalysisR::tfidf_features(inp$texts[keep], min_docfreq = 2)
  core <- inp$core[keep]
  result <- qc_confirm_themes(features, theme[keep])
  req(result)
  result$summary <- qc_confirm_row(result, "All")
  clustered <- if (!all(core)) qc_confirm_themes(features[core, , drop = FALSE], theme[keep][core])
  if (!is.null(clustered)) result$summary <- rbind(result$summary, qc_confirm_row(clustered, "Clustered only"))
  qc_labels_confirm_rv(result)
  checked <- sum(tab$coder2_check %in% c("agree", "revise"))
  summary_lines <- c(
    sprintf("Themes: %d", length(unique(theme[keep]))),
    sprintf("Coder 1: labeled %d of %d topics", sum(labeled), nrow(tab)),
    sprintf("Coder 2: checked %d of %d labels", checked, nrow(tab)),
    "",
    if (!all(labeled)) "Empty Final Labels use the LLM label. Validate each one in Final Label.",
    if (checked == 0) "Pick agree or revise in Coder 2 Check.")
  showModal(modalDialog(title = "Themes Confirmed",
                        tags$pre(class = "shiny-text-output", paste(summary_lines, collapse = "\n")),
                        easyClose = TRUE, footer = modalButton("Close")))
})

output$qc_stm_quality <- renderUI({
  inp <- qc_topic_inputs()
  req(inp, inp$model_name == "STM")
  topics <- rownames(inp$word_scores)
  quality <- tibble::tibble(Topic = topics, `Top words` = unname(inp$top_words[topics]),
                            `Semantic coherence` = stm::semanticCoherence(topic_model_result(), out()$documents),
                            Exclusivity = stm::exclusivity(topic_model_result()))
  quality_view <- DT::datatable(quality, rownames = FALSE, selection = "none",
                                caption = "STM Topic Quality Before Merging",
                                options = list(pageLength = 5, dom = "tip", scrollX = TRUE))
  tagList(DT::formatRound(quality_view, 3:4, 2),
          tags$p(class = "qc-tip", "Higher is better for both. They describe the STM topics, not your themes."))
})

output$qc_labels_confirmation <- renderUI({
  result <- qc_labels_confirm_rv()
  if (is.null(result)) {
    return(tags$p(class = "qc-tip", if (is.null(qc_themes_report())) "Label the topics in Label the Themes first."
                                    else "Click Confirm Themes to see the results here."))
  }
  units_name <- paste0(qc_text_unit(), "s")
  overall <- result$summary
  names(overall)[1:2] <- c(paste(units_name, "used"), units_name)
  by_theme <- result$by_category %>%
    dplyr::arrange(dplyr::desc(support)) %>%
    dplyr::transmute(Theme = category, Texts = support, Precision = precision, Recall = recall, F1 = f1)
  names(by_theme)[2] <- units_name
  tagList(
    tags$p(class = "qc-tip",
           "Elastic-net classifier on TF-IDF words, 5-fold CV. Majority-class accuracy is what guessing the largest theme gives."),
    DT::formatRound(DT::datatable(overall, rownames = FALSE,
                                  caption = "Pattern Confirmation With Cross-Validated Elastic-Net Classification",
                                  options = list(dom = "t", ordering = FALSE, scrollX = TRUE)), 5:8, 2),
    tags$br(),
    DT::formatRound(DT::datatable(by_theme, rownames = FALSE, caption = "Pattern Confirmation by Theme",
                                  options = list(pageLength = 5, dom = "tip", scrollX = TRUE)), 3:5, 2),
    tags$br()
  )
})

qc_themes_report <- reactive({
  inp <- qc_label_inputs()
  tab <- qc_labels_rv()
  req(inp, tab)
  row <- match(inp$topics, tab$topic)
  theme_label <- qc_final_labels(tab)
  units <- tibble::tibble(unit_id = inp$ids, document = inp$documents,
                          topic = inp$topics, topics = tab$topics[row], theme = theme_label[row],
                          unit_text = inp$texts)
  theme_units <- dplyr::filter(units, !is.na(theme), nzchar(theme))
  if (nrow(theme_units) == 0) return(NULL)
  n_documents <- dplyr::n_distinct(units$document)
  themes_tab <- theme_units %>%
    dplyr::summarize(Topics = paste(unique(topics), collapse = ", "), Sentences = dplyr::n(), Documents = dplyr::n_distinct(document), .by = theme) %>%
    dplyr::mutate(`% of documents` = 100 * Documents / n_documents) %>%
    dplyr::rename(Theme = theme) %>%
    dplyr::arrange(dplyr::desc(Sentences))
  confirmation <- qc_labels_confirm_rv()
  if (!is.null(confirmation)) {
    theme_f1 <- dplyr::select(confirmation$by_category, Theme = category, F1 = f1)
    themes_tab <- dplyr::left_join(themes_tab, theme_f1, by = "Theme")
  }
  names(themes_tab)[names(themes_tab) == "Sentences"] <- paste0(qc_text_unit(), "s")

  unit_vectors <- inp$vectors / sqrt(rowSums(inp$vectors^2))
  theme_rows <- match(theme_units$unit_id, inp$ids)
  centroids <- rowsum(unit_vectors[theme_rows, , drop = FALSE], theme_units$theme)
  centroids <- centroids / sqrt(rowSums(centroids^2))
  theme_units$similarity <- inp$shares[theme_rows] %||% rowSums(unit_vectors[theme_rows, , drop = FALSE] *
                                                                  centroids[theme_units$theme, , drop = FALSE])
  quotes_tab <- theme_units %>%
    dplyr::slice_max(similarity, n = 2, by = theme, with_ties = FALSE) %>%
    dplyr::transmute(Theme = theme, Document = document, Similarity = similarity, Quote = unit_text)
  if (inp$model_name == "STM") names(quotes_tab)[3] <- "Topic share"

  doc_columns <- united_tbl()[as.integer(sub("^doc", "", theme_units$document)),
                              setdiff(names(united_tbl()), "united_texts")]
  sentences_tab <- dplyr::bind_cols(dplyr::select(theme_units, unit_id, document), doc_columns,
                                    dplyr::select(theme_units, topic, theme, unit_text))
  stats::setNames(list(themes_tab, quotes_tab, sentences_tab),
                  c("themes", "quotes", tolower(paste0(qc_text_unit(), "s"))))
})

output$has_qc_report <- reactive(!is.null(qc_label_inputs()) && !is.null(qc_themes_report()))
outputOptions(output, "has_qc_report", suspendWhenHidden = FALSE)

qc_theme_topics <- reactive({
  inp <- qc_label_inputs()
  tab <- qc_labels_rv()
  req(inp, tab)
  dplyr::na_if(qc_final_labels(tab)[match(inp$topics, tab$topic)], "")
})

output$qc_theme_tree <- plotly::renderPlotly({
  themes <- qc_theme_topics()
  inp <- qc_label_inputs()
  if (inp$model_name == "STM") {
    tab <- qc_labels_rv()
    named <- stats::setNames(dplyr::na_if(qc_final_labels(tab), ""), tab$topic)[rownames(inp$word_scores)]
    kept <- !is.na(named)
    weights <- rowsum(inp$topic_weights[kept], named[kept])[, 1]
    scores <- rowsum(inp$word_scores[kept, , drop = FALSE] * inp$topic_weights[kept], named[kept]) / weights
  } else {
    scores <- TextAnalysisR::score_topic_words(inp$texts, themes, stop_words = inp$stop_words)
  }
  req(nrow(scores) > 1)
  TextAnalysisR::plot_topic_hierarchy(scores, labels = stats::setNames(rownames(scores), rownames(scores)),
                                      sizes = table(themes), level = "themes",
                                      unit = tolower(paste0(qc_text_unit(), "s")),
                                      vectors = if (inp$model_name != "STM") inp$vectors, topics = themes,
                                      title = paste("Theme Hierarchy by", if (inp$model_name == "STM") "Word Similarity"
                                                                          else "Similarity in Meaning"),
                                      top_words = if (inp$model_name == "STM") {
                                        qc_frex_words(scores, inp$word_counts, base::colnames(scores))
                                      })
})

output$qc_labels_report_view <- renderUI({
  report <- qc_themes_report()
  if (is.null(report)) return(tags$p(class = "qc-tip", "Label the topics in Label the Themes first."))
  themes_view <- DT::datatable(report$themes, rownames = FALSE, caption = "Themes",
                               options = list(pageLength = 5, dom = "tip", scrollX = TRUE,
                                              columnDefs = list(list(className = "qc-theme-name", targets = 0))))
  merged <- nrow(report$themes) < length(qc_topic_inputs()$topic_names)
  tagList(
    tags$p(class = "qc-tip",
           sprintf("Topics with the same Final Label form one theme. Percent is out of %d documents.",
                   dplyr::n_distinct(qc_label_inputs()$documents))),
    themes_view %>%
      DT::formatRound("% of documents", 1) %>%
      DT::formatRound(intersect("F1", names(report$themes)), 2),
    if (merged && nrow(report$themes) > 1) {
      plotly::plotlyOutput("qc_theme_tree", height = max(320, 120 + 29 * nrow(report$themes)), width = "100%")
    }
  )
})

output$qc_labels_report_download <- downloadHandler(
  filename = function() "themes-report.xlsx",
  content = function(file) openxlsx::write.xlsx(qc_themes_report(), file)
)
