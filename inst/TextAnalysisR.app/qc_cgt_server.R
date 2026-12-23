# Qualitative coding: project file, group ruling, annotation, blind holdout
# Sourced inside the server function, so it shares the session's reactives.

qc_code_palette <- c("#378ADD", "#1D9E75", "#EF9F27", "#7F77DD",
                     "#D85A30", "#D4537E", "#639922", "#888780")
qc_fallback_color <- "#888780"

session$allowReconnect(TRUE)

qc_project <- reactiveVal(TextAnalysisR::new_coding_project("coder1"))
qc_coder <- reactiveVal("coder1")
qc_save_status <- reactiveVal("Not saved yet")
qc_ann_index <- reactiveVal(1L)
qc_autosave_ok <- reactiveVal(FALSE)
qc_saved_this_session <- reactiveVal(FALSE)
qc_pending_file <- reactiveVal(NULL)

qc_rulings_rv <- reactiveVal(isolate(qc_project())$rulings)
qc_new_units_rv <- reactiveVal(isolate(qc_project())$new_units)
qc_holdout_rv <- reactiveVal(isolate(qc_project())$holdout)
qc_detection_rv <- reactiveVal(NULL)
qc_residue_round <- reactiveVal(1L)
qc_colors_rv <- reactiveVal(character(0))
qc_locked_rv <- reactiveVal(FALSE)
qc_ai_drafts <- reactiveVal(NULL)
qc_opened <- reactiveVal(0L)
qc_loaded <- reactiveVal(0L)
qc_new_groups <- reactiveVal(tibble::tibble(label = character(0), definition = character(0),
                                            unit_id = character(0), memo = character(0)))

qc_set_project <- function(p) {
  qc_project(p)
  qc_rulings_rv(p$rulings)
  qc_residue_round(1L)
  qc_new_units_rv(p$new_units)
  qc_holdout_rv(p$holdout)
  qc_detection_rv(p$detection)
  cb <- p$codebook[!is.na(p$codebook$code) & nzchar(p$codebook$code), , drop = FALSE]
  qc_colors_rv(stats::setNames(cb$color, cb$code))
  qc_locked_rv(!is.null(p$codebook_locked))
}

qc_edit_project <- function(fn) qc_set_project(fn(isolate(qc_project())))

qc_log_ai_run <- function(step, runs) {
  p <- isolate(qc_project())
  runs$step <- step
  p$ai_runs <- dplyr::bind_rows(p$ai_runs, runs[names(p$ai_runs)])
  qc_set_project(p)
}

qc_block_locked <- function() {
  if (!isolate(qc_locked_rv())) return(FALSE)
  showNotification("The codebook is locked. Unlock it in Confirm to edit.", type = "warning", duration = 7)
  TRUE
}

qc_block_holdout <- function(id) {
  p <- isolate(qc_project())
  if (!(id %in% p$holdout$unit_id) || !any(p$ai_runs$step == "holdout")) return(FALSE)
  showNotification("Holdout codes are locked after AI codes were added in Agreement.", type = "warning", duration = 7)
  TRUE
}

qc_color <- function(colors, code) {
  col <- unname(colors[code])
  ifelse(is.na(col), qc_fallback_color, col)
}

qc_doc_id <- function(unit_id) sub("\\.[0-9]+$", "", unit_id)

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
  qc_edit_project(function(p) {
    p$coder <- new
    p$assignments$coder[p$assignments$coder == old] <- new
    p$rulings$coder[p$rulings$coder == old] <- new
    p$units_read$coder[p$units_read$coder == old] <- new
    p$positionality$coder[p$positionality$coder == old] <- new
    p
  })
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

qc_project_debounced <- debounce(reactive(qc_project()), 1500)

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
  qc_set_project(p)
  qc_coder(p$coder)
  updateTextInput(session, "qc_coder_name", value = p$coder)
  statement <- p$positionality$statement[p$positionality$coder == p$coder]
  updateTextAreaInput(session, "qc_reflexivity", value = if (length(statement)) statement[length(statement)] else "")
  updateTextInput(session, "qc_context", value = dplyr::coalesce(p$context, ""))
  qc_ai_drafts(NULL)
  qc_new_groups(qc_new_groups()[0, ])
  qc_opened(isolate(qc_opened()) + 1L)
  qc_loaded(isolate(qc_loaded()) + 1L)
  if (nrow(p$codebook) > 0) qc_codebook(p$codebook)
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
  tbls <- c("codebook", "assignments", "memos", "rulings", "units_read", "holdout", "ai_runs", "topic_labels")
  p[tbls] <- Map(to_tbl, copy[tbls], p[tbls])
  new_units_template <- tibble::tibble(round = integer(0), group = character(0), unit_id = character(0))
  p$new_units <- to_tbl(copy$new_units, new_units_template)
  if (!is.null(copy$detection$unit_ids)) {
    p$detection <- list(unit_ids = as.character(unlist(copy$detection$unit_ids)),
                        groups = as.character(unlist(copy$detection$groups)))
  }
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

# codebook kept in the project, each code with a fixed color

qc_with_colors <- function(cb) {
  if (is.null(cb) || nrow(cb) == 0) return(cb)
  cb[] <- lapply(cb, as.character)
  if (!"example" %in% names(cb)) cb$example <- NA_character_
  if (!"color" %in% names(cb)) cb$color <- NA_character_
  if (!"theme" %in% names(cb)) cb$theme <- NA_character_
  if (!"llm_label" %in% names(cb)) cb$llm_label <- NA_character_
  cb$color[!grepl("^#[0-9A-Fa-f]{6}$", cb$color %||% "")] <- NA_character_
  free <- setdiff(qc_code_palette, cb$color)
  need <- which(is.na(cb$color))
  cb$color[need] <- rep_len(if (length(free)) free else qc_code_palette, length(need))
  cb[, c("code", "llm_label", "definition", "example", "color", "theme")]
}

observeEvent(qc_codebook(), {
  cb <- qc_with_colors(qc_codebook())
  if (is.null(cb)) return()
  qc_edit_project(function(p) {
    p$codebook <- tibble::as_tibble(cb)
    p
  })
}, ignoreNULL = TRUE)

observeEvent(qc_suggestions(), {
  s <- qc_suggestions()
  if (is.null(s)) return()
  confirmed <- s[s$status %in% c("accepted", "edited"), , drop = FALSE]
  rows <- tibble::tibble(
    doc_id = as.character(confirmed$doc_id), unit_id = as.character(confirmed$unit_id),
    start = as.integer(confirmed$start), end = as.integer(confirmed$end),
    code = as.character(confirmed$code), coder = isolate(qc_coder()),
    confidence = as.numeric(confirmed$confidence), rationale = as.character(confirmed$rationale),
    status = "ai-confirmed", timestamp = Sys.time(), stage = "annotate")
  covered <- unique(as.character(s$unit_id))
  qc_edit_project(function(p) {
    stale <- p$assignments$status == "ai-confirmed" & p$assignments$unit_id %in% covered
    p$assignments <- dplyr::bind_rows(p$assignments[!stale, ], rows)
    p
  })
})

# units, detected groups, and replayed rounds

qc_stm_units <- reactive({
  texts <- analysis_texts()
  ids <- names(texts)
  doc_index <- as.integer(sub("^doc", "", sub("\\..*$", "", ids)))
  row <- match(paste0("text", doc_index), names(out()$documents))
  theta <- topic_model_result()$theta[row, , drop = FALSE]
  groups0 <- as.character(max.col(theta, ties.method = "first"))
  groups0[is.na(row)] <- "0"
  theta[is.na(row), ] <- 1 / ncol(theta)
  clean <- gsub("\r\n?", "\n", unname(as.character(texts)))
  list(ids = ids, texts = stats::setNames(clean, ids), emb = theta, groups0 = groups0)
})

qc_units <- reactive({
  model <- topic_model_result()
  if (!is.null(model) && identical(topic_model_type(), "stm")) return(qc_stm_units())
  emb <- model$embeddings %||% embeddings_cache$embeddings
  if (is.null(model) || is.null(model$topic_assignments) || is.null(emb)) return(NULL)
  texts <- residue_texts() %||% analysis_texts()
  if (length(texts) != nrow(emb) || length(texts) != length(model$topic_assignments)) return(NULL)
  ids <- names(texts) %||% paste0("u", seq_along(texts))
  clean <- gsub("\r\n?", "\n", unname(as.character(texts)))
  list(ids = as.character(ids), texts = stats::setNames(clean, ids),
       emb = emb, groups0 = as.character(model$cluster_assignments %||% model$topic_assignments))
})

qc_detection <- reactive({
  u <- qc_units()
  if (is.null(u)) return(list(groups = NULL, mismatch = FALSE))
  saved <- qc_detection_rv()
  if (!is.null(saved)) {
    if (identical(saved$unit_ids, u$ids)) return(list(groups = saved$groups, mismatch = FALSE))
    return(list(groups = u$groups0, mismatch = TRUE))
  }
  list(groups = u$groups0, mismatch = nrow(qc_rulings_rv()) > 0)
})

qc_replay <- reactive({
  u <- qc_units()
  d <- qc_detection()
  if (is.null(u) || is.null(d$groups)) return(list(groups = NULL, error = NULL))
  if (d$mismatch) return(list(groups = d$groups, error = "mismatch"))
  r <- qc_rulings_rv()
  named <- stats::setNames(d$groups, u$ids)
  tryCatch(
    list(groups = unname(suppressWarnings(TextAnalysisR::replay_rulings(named, r, u$emb, qc_new_units_rv()))),
         error = NULL),
    error = function(e) list(groups = d$groups, error = conditionMessage(e)))
})

qc_groups <- reactive(dplyr::coalesce(qc_replay()$groups, "0"))

qc_round <- reactive({
  ruled <- qc_rulings_rv()$round + 1L
  memo_rounds <- qc_project()$memos$round
  as.integer(max(c(1L, ruled, memo_rounds, qc_residue_round()), na.rm = TRUE))
})

qc_settled <- reactive(TextAnalysisR::ruling_settled(qc_rulings_rv()))

# source lines in the sidebars

qc_tag <- function(label, kind) tags$span(class = paste("qc-tag", kind), label)
qc_src_row <- function(key, ...) div(class = "qc-route-item", tags$span(class = "qc-route-key", key), ...)

qc_codebook_line <- reactive({
  cb <- qc_codebook()
  src <- qc_codebook_source()
  if (is.null(cb) || nrow(cb) == 0) return(tagList(qc_tag("None", "qc-tag-plain")))
  n_codes <- sum(nzchar(cb$code))
  tagList(lapply(if (length(src)) src else "Project file",
                 function(x) qc_tag(x, if (grepl("^Topic labels", x)) "qc-tag-topic" else "qc-tag-plain")),
          sprintf("%d %s", n_codes, if (n_codes == 1) "code" else "codes"))
})

output$qc_src_codebook <- renderUI(div(class = "qc-route", qc_src_row("Source", qc_codebook_line())))

output$qc_src_groups <- renderUI({
  u <- qc_units()
  div(class = "qc-route", qc_src_row("Groups",
    if (is.null(u)) qc_tag("None", "qc-tag-plain") else
      tagList(qc_tag(if (identical(topic_model_type(), "stm")) "STM" else "Embedding model", "qc-tag-topic"),
              sprintf("%d groups, round %d%s", length(unique(setdiff(qc_groups(), "0"))), qc_round(),
                      if (is.null(residue_texts())) "" else sprintf(" from %d uncoded units", length(residue_texts()))))))
})

output$qc_src_coding <- renderUI({
  cb <- qc_codebook()
  s <- qc_suggestions()
  with_examples <- !is.null(cb) && "example" %in% names(cb) && any(!is.na(cb$example) & nzchar(cb$example))
  div(class = "qc-route",
      qc_src_row("Codebook", qc_codebook_line()),
      qc_src_row("Unit", qc_tag(switch(input$analysis_unit %||% "paragraph", sentence = "Sentence",
                                       paragraph = "Paragraph", "Whole document"), "qc-tag-plain")),
      qc_src_row("Mode", qc_tag(if (with_examples) "AI with examples" else "AI zero-shot", "qc-tag-ai")))
})

# stepper

output$qc_holdout_notice <- renderUI({
  p <- qc_project()
  if (is.null(qc_units()) || nrow(p$holdout) > 0) return(NULL)
  tags$p(class = "qc-tip",
    "Draw the blind holdout before ruling or annotating; units opened first cannot be held out. ",
    actionLink("qc_go_agree_first", "Draw a holdout"))
})

observeEvent(input$qc_go_agree_first, if (input$qc_go_agree_first > 0) updateTabsetPanel(session, "qual_coding_tabs", selected = "qc_agree"), ignoreInit = TRUE)


# group ruling

output$has_qc_groups <- reactive(!is.null(qc_units()))
outputOptions(output, "has_qc_groups", suspendWhenHidden = FALSE)

qc_group_key <- function(g) paste0("g", g)
qc_rid <- function(prefix, round, g) paste0(prefix, isolate(qc_opened()), "_", round, "_", gsub("[^A-Za-z0-9]", "_", g))

qc_known <- reactive({
  r <- qc_rulings_rv()
  r <- r[!is.na(r$label) & nzchar(r$label), , drop = FALSE]
  r <- r[order(r$round, decreasing = TRUE), , drop = FALSE]
  r[!duplicated(r$group), c("group", "label", "definition"), drop = FALSE]
})

qc_known_label <- function(g, column) {
  k <- isolate(qc_known())
  hit <- k[[column]][k$group == g]
  if (length(hit)) hit[1] else ""
}

qc_evidence <- reactive({
  u <- qc_units()
  g <- qc_groups()
  req(u, g)
  if (length(unique(setdiff(g, "0"))) < 2) return(NULL)
  TextAnalysisR::group_evidence(u$emb, g, unit_ids = u$ids, hide = qc_holdout_rv()$unit_id)
})

qc_log_read <- function(ids, step) {
  if (length(ids) == 0) return()
  round <- isolate(qc_round())
  coder <- isolate(qc_coder())
  qc_edit_project(function(p) {
    p$units_read <- TextAnalysisR::log_units_read(p$units_read, ids, round = round, step = step, coder = coder)
    p
  })
}

observeEvent(list(qc_evidence(), input$qual_coding_tabs, input$main_navbar), {
  ev <- qc_evidence()
  shown <- identical(input$main_navbar, "Qualitative Analysis") && identical(input$qual_coding_tabs, "qc_ruling")
  if (is.null(ev) || !shown || qc_settled()) return()
  if (!is.null(qc_replay()$error)) return()
  qc_log_read(unique(unlist(c(ev$random_units, ev$boundary_unit, ev$neighbor_units))), "ruling")
}, ignoreNULL = FALSE)

output$qc_ruling_status <- renderUI({
  qc_opened()
  ev <- qc_evidence()
  if (is.null(ev)) return(NULL)
  round <- qc_round()
  done <- sum(vapply(ev$group, function(g) !is.null(input[[qc_rid("qc_v_", round, g)]]), logical(1)))
  read <- length(unique(qc_project()$units_read$unit_id))
  tagList(
    div(class = "qc-round-head",
        tags$span(class = "qc-round-n", if (qc_settled()) "Settled" else paste("Round", round)),
        tags$span(sprintf("%d of %d groups ruled · %d units read", done, nrow(ev), read))),
    div(class = "qc-progress", div(style = sprintf("width:%d%%", round(100 * done / max(1, nrow(ev)))))))
})

output$qc_ruling_cards <- renderUI({
  qc_opened()
  replay <- qc_replay()
  if (!is.null(replay$error)) {
    return(div(class = "qc-empty", role = "alert",
               if (identical(replay$error, "mismatch"))
                 "This project's rounds were ruled on a different topic model run. Re-run that model, or start a new project, before ruling further."
               else paste("The saved rounds could not be replayed:", replay$error)))
  }
  ev <- qc_evidence()
  u <- qc_units()
  if (is.null(ev)) return(div(class = "qc-empty", "At least two groups are needed to rule."))
  if (qc_settled()) {
    return(div(class = "qc-empty",
               tags$i(class = "fa fa-check-circle", `aria-hidden` = "true"),
               " Refinement settled: the last round kept every group. The codebook holds the final labels."))
  }
  round <- qc_round()
  drafts <- qc_ai_drafts()
  if (!identical(drafts$round[1], round)) drafts <- NULL
  quote_list <- function(ids) tags$ul(class = "qc-units", lapply(ids, function(i) tags$li(u$texts[[i]])))
  lapply(seq_len(nrow(ev)), function(j) {
    g <- ev$group[j]
    others <- setdiff(ev$group, g)
    hit <- if (is.null(drafts)) NULL else drafts[drafts$group == g, , drop = FALSE]
    typed_label <- isolate(input[[qc_rid("qc_l_", round, g)]])
    typed_definition <- isolate(input[[qc_rid("qc_d_", round, g)]])
    typed_memo <- isolate(input[[qc_rid("qc_memo_", round, g)]])
    typed_verdict <- isolate(input[[qc_rid("qc_v_", round, g)]])
    typed_merge <- isolate(input[[qc_rid("qc_m_", round, g)]])
    llm_ready <- NROW(hit) && hit$source[1] != "known" && hit$label[1] != "(no AI suggestion)"
    llm_label <- if (llm_ready) hit$label[1] else qc_known_label(g, "label")
    llm_definition <- if (llm_ready) hit$definition[1] else qc_known_label(g, "definition")
    start_label <- if (nzchar(typed_label %||% "")) typed_label else llm_label
    start_definition <- if (nzchar(typed_definition %||% "")) typed_definition else llm_definition
    start_memo <- typed_memo %||% if (NROW(hit)) hit$own_memo[1] else ""
    hint <- if (ev$separation[j] > ev$coherence[j]) {
      tags$p(class = "qc-hint", sprintf("Separation (%.2f) exceeds coherence (%.2f): check the closest units for a merge.",
                                        ev$separation[j], ev$coherence[j]))
    }
    div(class = "qc-card",
        div(class = "qc-card-head",
            tags$strong(sprintf("%s · n = %d", qc_group_key(g), ev$n[j])),
            tags$span(sprintf("coherence %.2f · nearest %s · separation %.2f",
                              ev$coherence[j], qc_group_key(ev$nearest[j]), ev$separation[j]))),
        hint,
        div(class = "qc-card-body",
            div(class = "qc-evidence",
                tags$h6("Three random units: one idea?"), quote_list(ev$random_units[[j]]),
                tags$h6("Furthest member: does the definition cover it?"), quote_list(ev$boundary_unit[[j]]),
                tags$h6(sprintf("Closest units from %s: do they belong here?", qc_group_key(ev$nearest[j]))),
                quote_list(ev$neighbor_units[[j]]),
                tags$button(type = "button", class = "btn btn-link qc-more", `data-group` = g,
                            "Read further into this group")),
            div(class = "qc-decision",
                if (NROW(hit) && hit$source[1] != "known") {
                  div(class = "qc-llm-label",
                      tags$h6("LLM label"),
                      tags$p(tags$span(class = "qc-llm-name", hit$label[1])),
                      if (nzchar(hit$definition[1])) tags$p(hit$definition[1]))
                },
                textInput(qc_rid("qc_l_", round, g), "Your label (name the act)", value = start_label),
                textAreaInput(qc_rid("qc_d_", round, g), "Your definition", rows = 3,
                              value = start_definition, placeholder = "A unit must state..."),
                textAreaInput(qc_rid("qc_memo_", round, g), "Memo", rows = 2, value = start_memo,
                              placeholder = "Why this label, and what does not fit"),
                radioButtons(qc_rid("qc_v_", round, g), "Verdict",
                             choices = c("Keep" = "keep", "Split" = "split", "Merge" = "merge", "Drop" = "drop"),
                             selected = typed_verdict %||% character(0), inline = TRUE),
                conditionalPanel(sprintf("input['%s'] == 'merge'", qc_rid("qc_v_", round, g)),
                                 selectInput(qc_rid("qc_m_", round, g), "Merge into",
                                             choices = stats::setNames(others, qc_group_key(others)),
                                             selected = typed_merge)))))
  })
})

observeEvent(input$qc_more, {
  g <- as.character(input$qc_more)
  u <- qc_units()
  req(u)
  hidden <- qc_holdout_rv()$unit_id
  members <- u$ids[qc_groups() == g & !u$ids %in% hidden]
  qc_log_read(members, "ruling")
  showModal(modalDialog(
    title = sprintf("%s: all %d units%s", qc_group_key(g), length(members),
                    if (length(hidden)) " (holdout units hidden)" else ""),
    size = "l", easyClose = TRUE,
    tags$ol(class = "qc-units", lapply(members, function(i) tags$li(u$texts[[i]]))),
    footer = modalButton("Close")))
})

qc_round_inputs <- function(ev, round) {
  tibble::tibble(
    group = ev$group,
    label = trimws(vapply(qc_rid("qc_l_", round, ev$group), function(id) input[[id]] %||% "", character(1))),
    definition = trimws(vapply(qc_rid("qc_d_", round, ev$group), function(id) input[[id]] %||% "", character(1))),
    memo = trimws(vapply(qc_rid("qc_memo_", round, ev$group), function(id) input[[id]] %||% "", character(1))),
    verdict = vapply(qc_rid("qc_v_", round, ev$group), function(id) input[[id]] %||% "", character(1)),
    merge_with = vapply(qc_rid("qc_m_", round, ev$group), function(id) input[[id]] %||% NA_character_, character(1)))
}

observeEvent(input$qc_reflexivity_save, {
  statement <- trimws(input$qc_reflexivity %||% "")
  if (!nzchar(statement)) {
    showNotification("Write your statement first.", type = "warning", duration = 7)
    return()
  }
  coder <- qc_coder()
  qc_edit_project(function(p) {
    p$positionality <- dplyr::bind_rows(p$positionality[p$positionality$coder != coder, ],
                                        tibble::tibble(coder = coder, statement = statement, timestamp = Sys.time()))
    p
  })
  showNotification("Statement saved.", type = "message", duration = 5)
})

observeEvent(input$qc_show_ai_labels, {
  if (qc_settled() || !is.null(qc_replay()$error)) return()
  ev <- qc_evidence()
  u <- qc_units()
  if (is.null(ev)) return()
  round <- qc_round()
  own <- qc_round_inputs(ev, round)
  unlabeled <- !own$group %in% qc_known()$group
  p <- qc_project()
  if (!any(p$positionality$coder == qc_coder() & nzchar(p$positionality$statement))) {
    showNotification("Save your reflexivity statement first.", type = "warning", duration = 7)
    return()
  }
  context <- trimws(input$qc_context %||% "")
  context <- if (nzchar(context)) context else NA_character_
  qc_edit_project(function(p) {
    p$context <- context
    p
  })
  asks_ai <- any(unlabeled)
  provider <- input$qc_provider %||% "openai"
  model <- switch(provider, openai = input$qc_openai_model, gemini = input$qc_gemini_model, NULL)
  api_key <- NULL
  if (asks_ai) {
    if (!gate_rate_limit("Group Labels")) return()
    api_key <- get_api_key(provider, input[[paste0("qc_", provider, "_api_key")]])
    if (!check_api_key(api_key, provider, "Group Labels")) return()
    spend_ai_call("Group Labels", provider, model)
  }
  TextAnalysisR:::show_loading_notification("Drafting AI labels...", id = "qcGroupLabels")
  drafts <- tryCatch(
    TextAnalysisR::suggest_group_labels(ev, stats::setNames(qc_groups(), u$ids), u$texts,
                                        hide = qc_holdout_rv()$unit_id, known = qc_known(),
                                        context = if (is.na(context)) NULL else context,
                                        provider = provider, model = model, api_key = api_key),
    error = function(e) {
      showNotification(paste("AI labels error:", conditionMessage(e)), type = "error", duration = 10)
      NULL
    })
  TextAnalysisR:::remove_notification_by_id("qcGroupLabels")
  if (is.null(drafts)) return()
  drafts$label <- dplyr::if_else(is.na(drafts$label) | !nzchar(drafts$label), "(no AI suggestion)", drafts$label)
  drafts$definition <- dplyr::coalesce(drafts$definition, "")
  drafts$round <- round
  earlier <- qc_ai_drafts()
  if (!identical(earlier$round[1], round)) earlier <- NULL
  first <- dplyr::bind_rows(earlier[, c("group", "own_label", "own_definition", "own_memo")],
                            tibble::tibble(group = own$group, own_label = own$label,
                                           own_definition = own$definition, own_memo = own$memo))
  first <- first[!duplicated(first$group), , drop = FALSE]
  drafts$own_label <- first$own_label[match(drafts$group, first$group)]
  drafts$own_definition <- first$own_definition[match(drafts$group, first$group)]
  drafts$own_memo <- first$own_memo[match(drafts$group, first$group)]
  qc_ai_drafts(drafts)
})

observeEvent(qc_units(), {
  qc_ai_drafts(NULL)
  qc_new_groups(qc_new_groups()[0, ])
  qc_opened(isolate(qc_opened()) + 1L)
}, ignoreInit = TRUE)

observeEvent(input$qc_read_loose, {
  u <- qc_units()
  req(u)
  hidden <- qc_holdout_rv()$unit_id
  loose <- u$ids[qc_groups() == "0" & !u$ids %in% hidden]
  qc_log_read(loose, "residue")
  showModal(modalDialog(
    title = sprintf("Loose units: %d", length(loose)),
    size = "l", easyClose = TRUE,
    tags$ol(class = "qc-units", lapply(loose, function(i) tags$li(tags$code(i), " ", u$texts[[i]]))),
    footer = modalButton("Close")))
})

observeEvent(input$qc_new_add, {
  if (qc_settled()) {
    showNotification("Refinement has settled; there is no open round.", type = "message", duration = 5)
    return()
  }
  ids <- unique(trimws(unlist(strsplit(input$qc_new_units %||% "", "[,;[:space:]]+"))))
  ids <- ids[nzchar(ids)]
  label <- trimws(input$qc_new_label %||% "")
  definition <- trimws(input$qc_new_definition %||% "")
  if (!nzchar(label) || !nzchar(definition) || length(ids) == 0) {
    showNotification("Enter a label, a definition, and unit IDs.", type = "warning", duration = 7)
    return()
  }
  u <- qc_units()
  loose <- setdiff(u$ids[qc_groups() == "0"], qc_holdout_rv()$unit_id)
  if (!all(ids %in% loose)) {
    showNotification(paste("Not loose units:", paste(setdiff(ids, loose), collapse = ", ")), type = "warning", duration = 7)
    return()
  }
  pending <- qc_new_groups()
  if (label %in% pending$label || any(ids %in% pending$unit_id)) {
    showNotification("This label or a unit is already in a new category this round.", type = "warning", duration = 7)
    return()
  }
  added <- tibble::tibble(label = label, definition = definition, unit_id = ids,
                          memo = trimws(input$qc_new_memo %||% ""))
  qc_new_groups(dplyr::bind_rows(qc_new_groups(), added))
  updateTextInput(session, "qc_new_label", value = "")
  updateTextAreaInput(session, "qc_new_definition", value = "")
  updateTextAreaInput(session, "qc_new_units", value = "")
  updateTextAreaInput(session, "qc_new_memo", value = "")
  showNotification(sprintf("New category added with %d %s.", length(ids), if (length(ids) == 1) "unit" else "units"),
                   type = "message", duration = 5)
})

output$qc_new_list <- renderUI({
  added <- qc_new_groups()
  if (nrow(added) == 0) return(NULL)
  counts <- table(factor(added$label, levels = unique(added$label)))
  tags$p(class = "qc-tip", "This round: ", paste(sprintf("%s (%d)", names(counts), counts), collapse = ", "))
})

observeEvent(input$qc_close_round, {
  if (qc_block_locked()) return()
  if (qc_settled()) {
    showNotification("Refinement has settled; there is no open round.", type = "message", duration = 5)
    return()
  }
  if (!is.null(qc_replay()$error)) return()
  ev <- qc_evidence()
  if (is.null(ev)) return()
  round <- qc_round()
  drafts <- qc_ai_drafts()
  if (!identical(drafts$round[1], round) || !setequal(drafts$group, ev$group)) {
    showNotification("Click AI Labels first.", type = "warning", duration = 7)
    return()
  }
  final <- qc_round_inputs(ev, round)
  rows <- tibble::tibble(
    round = round, group = final$group, n = as.integer(ev$n), verdict = tolower(final$verdict),
    merge_with = ifelse(final$verdict == "merge", final$merge_with, NA_character_),
    label = final$label, definition = final$definition,
    own_label = drafts$own_label[match(final$group, drafts$group)],
    own_definition = drafts$own_definition[match(final$group, drafts$group)],
    draft_label = drafts$label[match(final$group, drafts$group)],
    draft_definition = drafts$definition[match(final$group, drafts$group)],
    coder = qc_coder(), timestamp = Sys.time(), stage = "refine")
  u <- qc_units()
  current <- stats::setNames(qc_groups(), u$ids)
  current[current == "0"] <- NA_character_
  added <- qc_new_groups()
  added_labels <- unique(added$label)
  added$group <- sprintf("n%d_%d", round, match(added$label, added_labels))
  problems <- TextAnalysisR::check_ruling(rows, current, new = added, hide = qc_holdout_rv()$unit_id)
  if (length(problems)) {
    showNotification(problems[1], type = "warning", duration = 7)
    return()
  }
  notes <- character(0)
  trial <- withCallingHandlers(
    TextAnalysisR::apply_ruling(qc_groups(), rows, u$emb),
    warning = function(w) {
      notes <<- c(notes, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  remaining <- length(setdiff(unique(stats::na.omit(trial)), "0")) + length(added_labels)
  if (remaining < 2) {
    showNotification("Keep at least two groups, or add a new category.", type = "warning", duration = 7)
    return()
  }
  first_added <- added[!duplicated(added$group), , drop = FALSE]
  added_rows <- tibble::tibble(
    round = round, group = first_added$group, n = as.integer(table(added$group)[first_added$group]),
    verdict = "new", label = first_added$label, definition = first_added$definition,
    coder = qc_coder(), timestamp = Sys.time(), stage = "refine")
  memos <- dplyr::bind_rows(tibble::tibble(group = final$group, memo = final$memo),
                            tibble::tibble(group = first_added$group, memo = first_added$memo))
  memos <- memos[nzchar(memos$memo), , drop = FALSE]
  qc_edit_project(function(p) {
    if (is.null(p$detection)) p$detection <- list(unit_ids = u$ids, groups = u$groups0)
    p$rulings <- dplyr::bind_rows(p$rulings, rows, added_rows)
    p$new_units <- dplyr::bind_rows(p$new_units, tibble::tibble(round = round, group = added$group, unit_id = added$unit_id))
    for (i in seq_len(nrow(memos))) {
      p$memos <- TextAnalysisR::add_memo(p$memos, "category", memos$group[i], memos$memo[i], round = round, stage = "refine")
    }
    p
  })
  qc_new_groups(qc_new_groups()[0, ])
  qc_ai_drafts(NULL)
  if (length(notes)) showNotification(paste(notes, collapse = " "), type = "warning", duration = 7)
  if (all(rows$verdict == "keep") && nrow(added) == 0) {
    found <- tibble::tibble(code = rows$label, llm_label = rows$draft_label, definition = rows$definition,
                            example = vapply(ev$random_units, function(ids) if (length(ids)) u$texts[[ids[1]]] else NA_character_,
                                             character(1)),
                            color = NA_character_)
    prior <- qc_codebook()
    kept <- if (is.null(prior) || nrow(prior) == 0) NULL else prior[!prior$code %in% found$code, , drop = FALSE]
    qc_codebook(qc_with_colors(dplyr::bind_rows(found, kept)))
    showNotification("Refinement settled: every group kept. The codebook now holds the final labels.",
                     type = "message", duration = 5)
  } else {
    showNotification(sprintf("Round %d closed. The next round shows the new groups.", round),
                     type = "message", duration = 5)
  }
})

output$qc_download_rulings <- downloadHandler(
  filename = function() paste0("ruling-log-", Sys.Date(), ".csv"),
  content = function(file) utils::write.csv(qc_project()$rulings, file, row.names = FALSE)
)

# annotation

qc_stage_of <- function(id) if (id %in% qc_holdout_rv()$unit_id) "confirm" else "annotate"

qc_ann_units <- reactive({
  u <- qc_units()
  src <- input$qc_ann_source %||% "loose"
  hidden <- qc_holdout_rv()$unit_id
  texts <- if (!is.null(u)) u$texts else {
    raw <- tryCatch(analysis_texts(), error = function(e) character(0))
    stats::setNames(gsub("\r\n?", "\n", unname(as.character(raw))), names(raw))
  }
  ids <- if (src == "holdout") hidden
         else if (is.null(u)) names(texts)
         else if (src == "loose") u$ids[qc_groups() == "0"]
         else u$ids[qc_groups() == sub("^group:", "", src)]
  if (src != "holdout") ids <- setdiff(ids, hidden)
  ids <- ids[ids %in% names(texts)]
  list(ids = ids, texts = texts)
})

observe({
  input$qual_coding_tabs
  u <- qc_units()
  groups <- if (is.null(u)) character(0) else sort(unique(setdiff(qc_groups(), "0")))
  hidden <- qc_holdout_rv()$unit_id
  n_loose <- if (is.null(u)) length(setdiff(names(tryCatch(analysis_texts(), error = function(e) NULL)), hidden))
             else sum(qc_groups() == "0" & !u$ids %in% hidden)
  choices <- c(stats::setNames("loose", sprintf("Loose units (%d)", n_loose)), "Blind holdout" = "holdout",
               if (length(groups)) stats::setNames(paste0("group:", groups), paste("Group", qc_group_key(groups))))
  current <- isolate(input$qc_ann_source)
  fallback <- if (n_loose > 0 || length(groups) == 0) "loose" else paste0("group:", groups[1])
  keep <- !is.null(current) && current %in% choices && !(current == "loose" && n_loose == 0)
  updateSelectInput(session, "qc_ann_source", choices = choices,
                    selected = if (keep) current else fallback)
})

observeEvent(input$qc_ann_source, qc_ann_index(1L))
observeEvent(input$qc_ann_prev, qc_ann_index(max(1L, qc_ann_index() - 1L)))
observeEvent(input$qc_ann_next, qc_ann_index(min(length(qc_ann_units()$ids), qc_ann_index() + 1L)))

qc_ann_current <- reactive({
  a <- qc_ann_units()
  if (length(a$ids) == 0) return(NULL)
  i <- min(qc_ann_index(), length(a$ids))
  id <- a$ids[i]
  list(i = i, n = length(a$ids), id = id, text = a$texts[[id]])
})

observeEvent(list(qc_ann_current()$id, input$qual_coding_tabs, input$main_navbar), {
  cur <- qc_ann_current()
  req(cur)
  shown <- identical(input$main_navbar, "Qualitative Analysis") && identical(input$qual_coding_tabs, "qc_annotate")
  if (shown) qc_log_read(cur$id, if (identical(isolate(input$qc_ann_source), "holdout")) "holdout" else "annotate")
})

observeEvent(qc_ann_current()$id, {
  cur <- qc_ann_current()
  m <- isolate(qc_project())$memos
  memo <- m$text[m$target_type == "unit" & m$target_id == cur$id]
  updateTextAreaInput(session, "qc_ann_memo", value = if (length(memo)) memo[length(memo)] else "")
})

qc_unit_row <- function(cur, start, end, code, status) {
  tibble::tibble(doc_id = qc_doc_id(cur$id), unit_id = cur$id, start = start, end = end,
                 code = code, coder = qc_coder(), confidence = NA_real_, rationale = NA_character_,
                 status = status, timestamp = Sys.time(), stage = qc_stage_of(cur$id))
}

qc_unit_spans <- function(p, id) {
  a <- p$assignments
  a[a$unit_id == id & a$coder == p$coder & a$status %in% TextAnalysisR:::.human_statuses, , drop = FALSE]
}

qc_highlight <- function(text, spans, colors) {
  spans <- spans[!is.na(spans$code), , drop = FALSE]
  if (nrow(spans) == 0) return(htmltools::htmlEscape(text))
  cuts <- sort(unique(c(1L, nchar(text) + 1L, spans$start, spans$end + 1L)))
  cuts <- cuts[cuts >= 1 & cuts <= nchar(text) + 1]
  pieces <- vapply(seq_len(length(cuts) - 1), function(k) {
    a <- cuts[k]
    b <- cuts[k + 1] - 1L
    seg <- htmltools::htmlEscape(substr(text, a, b))
    on <- spans[spans$start <= a & spans$end >= b, , drop = FALSE]
    on <- on[!duplicated(on$code), , drop = FALSE]
    if (nrow(on) == 0) return(seg)
    cols <- qc_color(colors, on$code)
    stops <- seq(0, 100, length.out = length(cols) + 1)
    bands <- paste(vapply(seq_along(cols), function(i) {
      sprintf("color-mix(in srgb, %s 32%%, transparent) %.0f%% %.0f%%", cols[i], stops[i], stops[i + 1])
    }, character(1)), collapse = ", ")
    sprintf("<mark class=\"qc-mark%s\" style=\"--qc-color:%s; --qc-bg:linear-gradient(to bottom, %s)\" title=\"%s\">%s</mark>",
            if (nrow(on) == 1) "" else " qc-multi", cols[1], bands,
            htmltools::htmlEscape(paste(on$code, collapse = " + "), TRUE), seg)
  }, character(1))
  paste(pieces, collapse = "")
}

output$qc_ann_panel <- renderUI({
  cur <- qc_ann_current()
  if (is.null(cur)) {
    return(div(class = "qc-empty",
               if (length(qc_ann_units()$texts) == 0) "Upload and unite texts first (Upload, then Preprocess)."
               else if ((input$qc_ann_source %||% "loose") == "holdout") "Draw the blind holdout in the Check tab first."
               else "No units to show for this source."))
  }
  p <- qc_project()
  spans <- qc_unit_spans(p, cur$id)
  colors <- qc_colors_rv()
  none <- any(spans$status == "human-none")
  coded <- spans[!is.na(spans$code), , drop = FALSE]
  tagList(
    div(class = "qc-ann-nav",
        tags$span(sprintf("Unit %d of %d · %s", cur$i, cur$n, cur$id)),
        div(actionButton("qc_ann_prev", NULL, icon = icon("arrow-left"), class = "btn-default btn-sm",
                         title = "Previous unit", `aria-label` = "Previous unit"),
            actionButton("qc_ann_next", NULL, icon = icon("arrow-right"), class = "btn-default btn-sm",
                         title = "Next unit", `aria-label` = "Next unit"))),
    div(class = "qc-ann-unit",
        div(id = "qc_ann_text", class = "qc-ann-text", `data-unit` = cur$id, HTML(qc_highlight(cur$text, spans, colors))),
        if (none) tags$p(class = "qc-hint", "Marked: no code fits this unit."),
        if (cur$id %in% p$holdout$unit_id && any(p$ai_runs$step == "holdout"))
          tags$p(class = "qc-hint", "Locked: AI codes were added for the holdout.")),
    div(class = "qc-chips",
        tags$span(class = "qc-chip-label", "Select a phrase, then a code:"),
        lapply(names(colors), function(k) {
          tags$button(type = "button", class = "qc-chip", style = sprintf("--qc-color:%s", qc_color(colors, k)),
                      `data-code` = k, k)
        }),
        tags$button(id = "qc_ann_none", type = "button", class = "action-button qc-chip qc-chip-none",
                    title = "No code fits this unit.", "None")),
    if (nrow(coded) > 0) {
      div(class = "qc-span-list",
          tags$span(class = "qc-chip-label", "Codes on this unit:"),
          lapply(seq_len(nrow(coded)), function(i) {
            phrase <- substr(cur$text, coded$start[i], coded$end[i])
            tags$button(type = "button", class = "qc-span-chip",
                        style = sprintf("--qc-color:%s", qc_color(colors, coded$code[i])),
                        `data-code` = coded$code[i], `data-start` = coded$start[i], `data-end` = coded$end[i],
                        `aria-label` = sprintf("Remove %s from \"%s\"", coded$code[i], phrase),
                        sprintf("%s: “%s”", coded$code[i], if (nchar(phrase) > 40) paste0(strtrim(phrase, 39), "…") else phrase),
                        tags$i(class = "fa fa-times", `aria-hidden` = "true"))
          }))
    },
    tags$p(class = "qc-tip",
           "Remove a code with ×. With no phrase selected, a chip codes the whole unit."))
})

output$qc_ann_doc <- renderUI({
  cur <- qc_ann_current()
  unit <- input$analysis_unit %||% "paragraph"
  req(cur, unit != "document")
  doc_id <- qc_doc_id(cur$id)
  united <- united_tbl()$united_texts
  doc <- gsub("\r\n?", "\n", united[[as.integer(sub("^doc", "", doc_id))]])
  units <- TextAnalysisR::split_texts(stats::setNames(doc, doc_id), unit)
  hit <- units[units$unit_id == cur$id, , drop = FALSE]
  req(nrow(hit) == 1)
  tags$details(class = "qc-ann-doc", open = if (isTRUE(isolate(input$qc_doc_open))) NA,
               ontoggle = "Shiny.setInputValue('qc_doc_open', this.open)",
               tags$summary(sprintf("Full document · %s", doc_id)),
               div(class = "qc-ann-doc-text",
                   substr(doc, 1, hit$start - 1),
                   tags$mark(class = "qc-doc-current", substr(doc, hit$start, hit$end)),
                   substr(doc, hit$end + 1, nchar(doc))))
})

observeEvent(input$qc_ann_apply, {
  cur <- qc_ann_current()
  req(cur)
  if (qc_block_holdout(cur$id)) return()
  code <- as.character(input$qc_ann_apply$code)
  sel <- input$qc_ann_apply$selection
  start <- 1L
  end <- nchar(cur$text)
  if (!is.null(sel) && identical(sel$unit, cur$id) && isTRUE(sel$end > sel$start)) {
    start <- max(1L, as.integer(sel$start) + 1L)
    end <- min(nchar(cur$text), as.integer(sel$end))
  }
  row <- qc_unit_row(cur, start, end, code, "human")
  qc_edit_project(function(p) {
    keep <- !(p$assignments$unit_id == cur$id & p$assignments$coder == p$coder & p$assignments$status == "human-none")
    p$assignments <- dplyr::bind_rows(p$assignments[keep, ], row)
    p
  })
})

observeEvent(input$qc_ann_remove, {
  cur <- qc_ann_current()
  req(cur)
  if (qc_block_holdout(cur$id)) return()
  r <- input$qc_ann_remove
  qc_edit_project(function(p) {
    a <- p$assignments
    hit <- a$unit_id == cur$id & a$coder == p$coder & a$status == "human" &
      a$code == as.character(r$code) & a$start == as.integer(r$start) & a$end == as.integer(r$end)
    p$assignments <- a[!hit, ]
    p
  })
})

observeEvent(input$qc_ann_none, {
  cur <- qc_ann_current()
  req(cur)
  if (qc_block_holdout(cur$id)) return()
  row <- qc_unit_row(cur, 1L, nchar(cur$text), NA_character_, "human-none")
  qc_edit_project(function(p) {
    mine <- p$assignments$unit_id == cur$id & p$assignments$coder == p$coder &
      p$assignments$status %in% TextAnalysisR:::.human_statuses
    p$assignments <- dplyr::bind_rows(p$assignments[!mine, ], row)
    p
  })
})

# themes

qc_themes <- reactive({
  cb <- qc_codebook()
  req(cb, "theme" %in% names(cb), any(!is.na(cb$theme) & nzchar(trimws(cb$theme))))
  TextAnalysisR::code_themes(qc_project()$assignments, cb)
})

output$has_qc_themes <- reactive(!is.null(tryCatch(qc_themes(), error = function(e) NULL)))
outputOptions(output, "has_qc_themes", suspendWhenHidden = FALSE)

output$qc_themes_table <- DT::renderDataTable({
  dt_table(setNames(qc_themes(), c("Theme", "Codes", "Code count", "Units", "Documents")),
           rownames = FALSE, selection = "none", options = list(dom = "t"))
})

# raw vs curated groups

qc_alignment <- reactive({
  u <- qc_units()
  req(u, nrow(qc_rulings_rv()) > 0)
  tryCatch(TextAnalysisR::align_categories(qc_groups(), u$groups0, unassigned = "0"), error = function(e) NULL)
})

output$has_qc_alignment <- reactive(!is.null(qc_alignment()))
outputOptions(output, "has_qc_alignment", suspendWhenHidden = FALSE)

output$qc_align_note <- renderUI({
  a <- qc_alignment()
  req(a)
  ari <- if (is.na(a$adjusted_rand)) "not defined" else format(round(a$adjusted_rand, 3), nsmall = 3)
  tags$p(class = "qc-tip", sprintf(
    "Adjusted Rand index %s over %d units: 1 means the rulings left the clusters unchanged, near 0 means unrelated.",
    ari, a$n))
})

output$qc_align_table <- DT::renderDataTable({
  b <- qc_alignment()$best_match
  req(b)
  dt_table(setNames(b, c("Curated group", "Raw cluster", "Units", "Share")), rownames = FALSE,
           selection = "none", options = list(dom = "t")) %>% DT::formatPercentage("Share", 1)
})

# saturation

qc_saturation <- reactive({
  a <- qc_project()$assignments
  a <- a[is.na(a$stage) | a$stage != "confirm", , drop = FALSE]
  TextAnalysisR::code_saturation(a, window = 10)
})

output$has_qc_saturation <- reactive(nrow(qc_saturation()$curve) > 0)
outputOptions(output, "has_qc_saturation", suspendWhenHidden = FALSE)

output$qc_saturation_note <- renderUI({
  s <- qc_saturation()$summary
  msg <- if (s$saturated) {
    sprintf("No new code in the last %d units (%d codes after %d units). Meaning saturation is not measured.",
            s$window, s$n_codes, s$n_units)
  } else if (is.na(s$last_new_step)) {
    sprintf("%d units coded, no codes yet.", s$n_units)
  } else {
    sprintf("New codes are still appearing: last new code at unit %d of %d (%d codes).", s$last_new_step, s$n_units, s$n_codes)
  }
  tags$p(class = "qc-tip", msg)
})

output$qc_saturation_plot <- plotly::renderPlotly({
  d <- qc_saturation()$curve
  req(nrow(d) > 0)
  d$tip <- sprintf("Unit %d: %d codes%s", d$step, d$distinct_codes,
                   ifelse(d$new_codes > 0, sprintf(" (+%d new)", d$new_codes), ""))
  p <- ggplot2::ggplot(d, ggplot2::aes(x = step, y = distinct_codes, text = tip)) +
    ggplot2::geom_step(color = "#4269BF", group = 1) +
    ggplot2::geom_point(data = d[d$new_codes > 0, , drop = FALSE], color = "#4269BF", size = 1.5) +
    ggplot2::labs(x = "Units coded", y = "Distinct codes") +
    ggplot2::scale_y_continuous(breaks = function(l) unique(round(pretty(l)))) +
    ggplot2::theme_minimal(base_size = 14)
  gg_to_plotly(p)
})

# memos

qc_memo_list <- function(memos) {
  if (nrow(memos) == 0) return(tags$p(class = "qc-tip", "No memos yet."))
  memos <- memos[order(memos$created, decreasing = TRUE), , drop = FALSE]
  tags$ul(class = "qc-memo-list", lapply(seq_len(nrow(memos)), function(i) {
    stage <- if (is.na(memos$stage[i])) "memo" else memos$stage[i]
    tags$li(tags$span(class = "qc-memo-meta", sprintf("%s, round %s", stage, memos$round[i])), memos$text[i])
  }))
}

observe({
  input$qual_coding_tabs
  codes <- qc_codebook()$code
  current <- isolate(input$qc_cat_memo_code)
  updateSelectInput(session, "qc_cat_memo_code", choices = codes, selected = intersect(c(current, codes), codes)[1])
})

observe({
  codes <- qc_codebook()$code
  updateSelectInput(session, "qc_cat_merge_into", choices = setdiff(codes, input$qc_cat_memo_code))
})

output$qc_cat_memo_list <- renderUI({
  req(input$qc_cat_memo_code)
  qc_memo_list(TextAnalysisR::get_memos(qc_project()$memos, "category", input$qc_cat_memo_code))
})

output$qc_ann_memo_list <- renderUI({
  cur <- qc_ann_current()
  req(cur)
  qc_memo_list(TextAnalysisR::get_memos(qc_project()$memos, "unit", cur$id))
})

qc_change_code <- function(action, code, target, txt) {
  memo_on <- if (action == "merge") target else code
  memo_text <- switch(action, note = txt,
                      merge = sprintf("Merged in %s. %s", code, txt),
                      split = sprintf("Split off %s. %s", target, txt),
                      drop = sprintf("Dropped. %s", txt))
  cb <- qc_codebook()
  if (action == "split") cb <- dplyr::bind_rows(cb, tibble::tibble(code = target, definition = ""))
  if (action %in% c("merge", "drop")) cb <- cb[cb$code != code, , drop = FALSE]
  s <- qc_suggestions()
  if (!is.null(s) && action == "merge") s$code[s$code %in% code] <- target
  if (!is.null(s) && action == "drop") s <- s[!s$code %in% code, , drop = FALSE]
  qc_edit_project(function(p) {
    p$memos <- TextAnalysisR::add_memo(p$memos, "category", memo_on, memo_text, round = qc_round(), stage = "refine")
    if (action == "merge") p$assignments$code[p$assignments$code %in% code] <- target
    if (action == "drop") p$assignments <- p$assignments[!p$assignments$code %in% code, , drop = FALSE]
    p$assignments <- dplyr::distinct(p$assignments, doc_id, unit_id, start, end, code, coder, .keep_all = TRUE)
    p
  })
  if (action != "note") qc_codebook(cb)
  if (action != "note" && !is.null(s)) qc_suggestions(s)
  if (action %in% c("merge", "split")) session$onFlushed(function() updateSelectInput(session, "qc_cat_memo_code", selected = memo_on))
  updateTextAreaInput(session, "qc_cat_memo", value = "")
  updateTextInput(session, "qc_cat_split_name", value = "")
  updateRadioButtons(session, "qc_cat_action", selected = "note")
  if (action == "drop") showNotification("Code dropped. The reason is kept in the memo export.", type = "message", duration = 5)
}

observeEvent(input$qc_cat_memo_save, {
  code <- input$qc_cat_memo_code
  txt <- trimws(input$qc_cat_memo %||% "")
  action <- input$qc_cat_action %||% "note"
  target <- switch(action, merge = input$qc_cat_merge_into %||% "", split = trimws(input$qc_cat_split_name %||% ""), "")
  req(nzchar(code %||% ""))
  if (!nzchar(txt)) return(showNotification("Write the reason in the memo first.", type = "warning", duration = 7))
  if (action %in% c("merge", "split") && !nzchar(target)) {
    return(showNotification(if (action == "merge") "Choose the code to merge into." else "Name the new code.",
                            type = "warning", duration = 7))
  }
  if (action == "split" && target %in% qc_codebook()$code) return(showNotification("That code already exists.", type = "warning", duration = 7))
  if (action != "note" && qc_block_locked()) return()
  if (action != "drop") return(qc_change_code(action, code, target, txt))
  n_coded <- sum(qc_project()$assignments$code %in% code)
  showModal(modalDialog(sprintf("Drop %s? %d coded %s will lose this code.", code, n_coded, if (n_coded == 1) "unit" else "units"),
    footer = tagList(modalButton("Cancel"), actionButton("qc_cat_drop_confirm", "Drop", class = "btn-primary"))))
})

observeEvent(input$qc_cat_drop_confirm, {
  removeModal()
  qc_change_code("drop", input$qc_cat_memo_code, "", trimws(input$qc_cat_memo %||% ""))
})

output$qc_download_memos <- downloadHandler(
  filename = function() paste0("memos-", Sys.Date(), ".csv"),
  content = function(file) utils::write.csv(qc_project()$memos, file, row.names = FALSE)
)

observeEvent(input$qc_ann_save_memo, {
  cur <- qc_ann_current()
  txt <- trimws(input$qc_ann_memo %||% "")
  req(cur)
  if (!nzchar(txt)) return(showNotification("Write a memo first.", type = "warning", duration = 7))
  qc_edit_project(function(p) {
    p$memos <- TextAnalysisR::add_memo(p$memos, "unit", cur$id, txt, round = qc_round(), stage = qc_stage_of(cur$id))
    p
  })
  showNotification("Memo saved.", type = "message", duration = 5)
})

# codebook lock for confirmation

output$qc_lock_status <- renderUI({
  locked <- qc_project()$codebook_locked
  if (is.null(locked)) return(NULL)
  n_codes <- sum(nzchar(qc_project()$codebook$code))
  tags$p(class = "qc-tip", title = format(locked, "Locked %Y-%m-%d %H:%M"),
            icon("lock"), sprintf(" Locked · %d %s", n_codes, if (n_codes == 1) "code" else "codes"))
})

output$qc_codebook_locked <- reactive(qc_locked_rv())
outputOptions(output, "qc_codebook_locked", suspendWhenHidden = FALSE)

observeEvent(qc_locked_rv(), {
  updateActionButton(session, "qc_lock_codebook", label = if (qc_locked_rv()) "Unlock" else "Lock")
})

observeEvent(input$qc_lock_codebook, {
  if (qc_locked_rv()) {
    showModal(modalDialog(
      "Unlocking lets the codes change after confirmation coding has started.",
      footer = tagList(modalButton("Cancel"), actionButton("qc_unlock_confirm", "Unlock", class = "btn-primary"))))
    return()
  }
  cb <- qc_codebook()
  if (is.null(cb) || !any(nzchar(cb$code))) {
    showNotification("Build a codebook first (Codebook tab).", type = "warning", duration = 7)
    return()
  }
  qc_edit_project(function(p) {
    p$codebook_locked <- Sys.time()
    p
  })
  showNotification("Codebook locked.", type = "message", duration = 5)
})

observeEvent(input$qc_unlock_confirm, {
  removeModal()
  qc_edit_project(function(p) {
    p$codebook_locked <- NULL
    p
  })
  showNotification("Codebook unlocked.", type = "message", duration = 5)
})

# blind holdout

output$qc_holdout_summary <- renderUI({
  p <- qc_project()
  u <- qc_units()
  total <- if (is.null(u)) length(analysis_texts()) else length(u$ids)
  read <- length(unique(p$units_read$unit_id[p$units_read$step != "holdout"]))
  tags$p(class = "qc-tip",
         if (nrow(p$holdout) > 0) sprintf("Holdout: %d units, hidden from coding.", nrow(p$holdout))
         else sprintf("%d of %d units unread.", total - read, total))
})

observe({
  input$qual_coding_tabs
  cats <- tryCatch(colnames_cat_doc(), error = function(e) character(0))
  updateSelectInput(session, "qc_holdout_strata", choices = c("None" = "", cats),
                    selected = isolate(input$qc_holdout_strata))
  all_columns <- tryCatch(setdiff(names(united_tbl()), "united_texts"), error = function(e) character(0))
  updateSelectInput(session, "qc_holdout_clusters", choices = c("None" = "", all_columns),
                    selected = isolate(input$qc_holdout_clusters))
})

observeEvent(input$qc_draw_holdout, {
  n <- input$qc_holdout_n
  if (is.null(n) || !is.finite(n) || n < 1) {
    showNotification("Enter a holdout size.", type = "warning", duration = 7)
    return()
  }
  u <- qc_units()
  ids <- if (!is.null(u)) u$ids else names(analysis_texts())
  p <- qc_project()
  if (nrow(p$holdout) > 0) {
    showNotification("A holdout is already drawn; drawing again would expose its units.", type = "warning", duration = 7)
    return()
  }
  strata_var <- input$qc_holdout_strata %||% ""
  cluster_var <- input$qc_holdout_clusters %||% ""
  if (nzchar(strata_var) && nzchar(cluster_var)) {
    showNotification("Use Spread across or Keep together, not both.", type = "warning", duration = 7)
    return()
  }
  by_var <- if (nzchar(cluster_var)) cluster_var else strata_var
  by_values <- NULL
  if (nzchar(by_var)) {
    tbl <- united_tbl()
    rows <- seq_len(nrow(tbl))
    named <- "doc_id" %in% names(tbl)
    keys <- c(paste0("doc", rows), if (named) as.character(tbl$doc_id))
    positions <- c(rows, if (named) rows)
    doc_index <- positions[match(qc_doc_id(ids), keys)]
    if (anyNA(doc_index)) {
      showNotification("These units cannot be traced to their source rows, so the holdout is drawn without grouping.",
                       type = "warning", duration = 7)
    } else {
      by_values <- as.character(tbl[[by_var]][doc_index])
    }
  }
  strata <- if (nzchar(strata_var)) by_values
  clusters <- if (nzchar(cluster_var)) by_values
  read <- p$units_read[p$units_read$step != "holdout", , drop = FALSE]
  picked <- tryCatch(
    withCallingHandlers(
      TextAnalysisR::draw_holdout(ids, read, n = n, strata = strata, clusters = clusters),
      warning = function(w) {
        showNotification(conditionMessage(w), type = "warning", duration = 7)
        invokeRestart("muffleWarning")
      }),
    error = function(e) {
      showNotification(conditionMessage(e), type = "error", duration = 8)
      NULL
    })
  if (is.null(picked)) return()
  qc_edit_project(function(p) {
    p$holdout <- tibble::tibble(unit_id = picked)
    p
  })
  showNotification(sprintf("Holdout of %d units drawn. Code them in Annotate (source: Blind holdout).", length(picked)),
                   type = "message", duration = 5)
})

qc_project_codes <- function(p, holdout_only) {
  a <- p$assignments[p$assignments$status %in% TextAnalysisR:::.human_statuses, , drop = FALSE]
  if (holdout_only && nrow(p$holdout) > 0) a <- a[a$unit_id %in% p$holdout$unit_id, , drop = FALSE]
  a[, c("doc_id", "unit_id", "start", "end", "code", "coder", "confidence", "status")]
}

# topic label table

qc_labels_llm <- reactiveVal(NULL)
qc_labels_rv <- reactiveVal(NULL)
qc_labels_version <- reactiveVal(0L)
qc_labels_confirm_rv <- reactiveVal(NULL)

qc_label_inputs <- reactive({
  model <- topic_model_result()
  is_stm <- identical(topic_model_type(), "stm")
  u <- if (is_stm) qc_stm_units() else qc_units()
  if (is.null(model) || is.null(u)) return(NULL)
  assigned <- if (is_stm) u$groups0 else as.character(model$topic_assignments)
  clustered <- if (is_stm) u$groups0 else as.character(model$cluster_assignments %||% model$topic_assignments)
  topics <- dplyr::na_if(paste0("g", assigned), "g0")
  stm_words <- if (is_stm) stm::labelTopics(model, n = 10)$frex else NULL
  keywords <- if (is_stm) split(stm_words, row(stm_words)) else model$topic_keywords
  scores <- if (is_stm) NULL else model$topic_keyword_scores[names(keywords)]
  word_tab <- tibble::tibble(topic = paste0("g", rep(names(keywords), lengths(keywords))),
                             word = unlist(keywords),
                             score = unlist(scores) %||% NA_real_)
  word_tab$word <- dplyr::if_else(is.na(word_tab$score), word_tab$word, sprintf("%s (%.3f)", word_tab$word, word_tab$score))
  top_words <- tibble::deframe(dplyr::summarize(word_tab, words = paste(word, collapse = ", "), .by = topic))
  list(ids = u$ids, texts = u$texts, vectors = u$emb, topics = stats::setNames(topics, u$ids),
       core = clustered != "0" & !is.na(topics), top_words = top_words,
       documents = sub("\\..*$", "", u$ids), model_name = if (is_stm) "STM" else "BERTopic")
})

qc_labels_key <- function(tab) sort(paste(tab$topic, tab$sentences, tab$top_words))

qc_labels_coded <- function(tab) {
  any(nzchar(dplyr::coalesce(c(tab$custom_label, tab$coder2_check, tab$coder2_note), "")))
}

output$has_qc_labels <- reactive(!is.null(qc_label_inputs()))
outputOptions(output, "has_qc_labels", suspendWhenHidden = FALSE)

observe({
  inp <- qc_label_inputs()
  req(inp)
  fresh <- TextAnalysisR::topic_label_table(inp$texts, inp$topics, inp$vectors, core = inp$core,
                                            labels = qc_labels_llm(), top_words = inp$top_words,
                                            participants = inp$documents, n_examples = 10)
  names(fresh)[names(fresh) == "participants"] <- "documents"
  old <- isolate(qc_labels_rv())
  saved <- isolate(qc_project())$topic_labels
  saved_fits <- identical(qc_labels_key(saved), qc_labels_key(fresh))
  old_fits <- identical(qc_labels_key(old), qc_labels_key(fresh))
  if (qc_labels_coded(saved) && !saved_fits && !old_fits) {
    showNotification("Saved labels belong to another topic model; labeling this one replaces them.",
                     type = "warning", duration = 7)
  }
  if (saved_fits && !old_fits) old <- saved
  row <- match(fresh$topic, old$topic)
  if (!identical(qc_labels_key(old), qc_labels_key(fresh))) row[] <- NA_integer_
  fresh$llm_label <- dplyr::coalesce(fresh$llm_label, old$llm_label[row])
  fresh$llm_definition <- dplyr::coalesce(fresh$llm_definition, old$llm_definition[row])
  fresh$custom_label <- dplyr::coalesce(old$custom_label[row], "")
  fresh$coder2_check <- dplyr::coalesce(old$coder2_check[row], "")
  fresh$coder2_note <- dplyr::coalesce(old$coder2_note[row], "")
  qc_labels_rv(fresh)
  qc_labels_confirm_rv(NULL)
  qc_labels_version(isolate(qc_labels_version()) + 1L)
})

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
  labels <- tryCatch({
    evidence <- TextAnalysisR::group_evidence(inp$vectors, core_topics, unit_ids = inp$ids, seed = 2026)
    TextAnalysisR::suggest_group_labels(evidence, core_topics, inp$texts,
                                        context = if (nzchar(context)) context else NULL,
                                        provider = provider, model = if (nzchar(model %||% "")) model else NULL,
                                        api_key = api_key, seed = 2026)
  }, error = function(e) {
    showNotification(paste("Topic labels error:", conditionMessage(e)), type = "error", duration = 10)
    NULL
  })
  TextAnalysisR:::remove_notification_by_id("qcTopicLabels")
  req(labels)
  qc_labels_llm(labels)
  showNotification("Labels suggested.", type = "message", duration = 5)
})

qc_labels_columns <- c("topic", "sentences", "llm_label", "custom_label", "coder2_check", "coder2_note")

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
    "  return '<select class=\"qc-check-select\" aria-label=\"coder2_check\" data-row=\"' + meta.row + '\">' +",
    "    options + '</select>';",
    "}"
  )
  check_change <- DT::JS(
    "$(table.table().body()).on('mousedown', 'tr.selected', function(e) { e.stopPropagation(); });",
    "table.on('change', 'select.qc-check-select', function() {",
    "  Shiny.setInputValue('qc_labels_check_cell', {row: $(this).data('row') + 1, value: this.value},",
    "                      {priority: 'event'});",
    "});"
  )
  DT::datatable(tab[, qc_labels_columns],
                rownames = FALSE, selection = list(mode = "single", selected = 1),
                colnames = c("Topic", "N", "LLM Label", "Custom Label", "Coder 2 Check", "Coder 2 Note"),
                caption = tags$caption(style = "caption-side: bottom;",
                                       "Double-click Custom Label or Coder 2 Note to edit, then press Enter. ",
                                       "For revise, write the suggested label and why in Coder 2 Note."),
                editable = list(target = "cell", disable = list(columns = c(0, 1, 2, 4))),
                callback = check_change,
                extensions = "Buttons",
                options = list(pageLength = 25, dom = "Bfrtip", scrollX = TRUE,
                               buttons = c("copy", "csv", "excel", "pdf", "print"),
                               columnDefs = list(list(targets = 4, render = check_select),
                                                 list(targets = c(4, 5), orderable = FALSE))))
})

qc_labels_proxy <- DT::dataTableProxy("qc_labels_table")

observeEvent(qc_labels_rv(), {
  tab <- qc_labels_rv()
  DT::replaceData(qc_labels_proxy, tab[, qc_labels_columns],
                  rownames = FALSE, resetPaging = FALSE, clearSelection = "none")
})

observeEvent(qc_labels_rv(), {
  tab <- qc_labels_rv()
  p <- isolate(qc_project())
  other_model <- !identical(qc_labels_key(p$topic_labels), qc_labels_key(tab))
  if (other_model && qc_labels_coded(p$topic_labels) && !qc_labels_coded(tab)) return()
  if (nrow(p$topic_labels) == 0 && !qc_labels_coded(tab) && all(is.na(tab$llm_label))) return()
  labels <- tibble::tibble(topic = tab$topic, sentences = as.integer(tab$sentences), top_words = tab$top_words,
                           llm_label = tab$llm_label, llm_definition = tab$llm_definition,
                           custom_label = tab$custom_label, coder2_check = tab$coder2_check,
                           coder2_note = tab$coder2_note)
  if (identical(labels, p$topic_labels)) return()
  p$topic_labels <- labels
  qc_project(p)
})

observeEvent(qc_loaded(), {
  tab <- qc_labels_rv()
  saved <- qc_project()$topic_labels
  req(tab, nrow(saved) > 0)
  if (!identical(qc_labels_key(saved), qc_labels_key(tab))) {
    showNotification("Saved labels belong to another topic model; labeling this one replaces them.",
                     type = "warning", duration = 7)
    return()
  }
  row <- match(tab$topic, saved$topic)
  restored <- c("llm_label", "llm_definition", "custom_label", "coder2_check", "coder2_note")
  tab[restored] <- saved[row, restored]
  tab$custom_label <- dplyr::coalesce(tab$custom_label, "")
  tab$coder2_check <- dplyr::coalesce(tab$coder2_check, "")
  tab$coder2_note <- dplyr::coalesce(tab$coder2_note, "")
  qc_labels_rv(tab)
  qc_labels_confirm_rv(NULL)
  qc_labels_version(qc_labels_version() + 1L)
}, ignoreInit = TRUE)

observeEvent(input$qc_labels_table_cell_edit, {
  edit <- input$qc_labels_table_cell_edit
  tab <- qc_labels_rv()
  column <- qc_labels_columns[edit$col + 1]
  tab[[column]][edit$row] <- trimws(edit$value)
  qc_labels_rv(tab)
  qc_labels_confirm_rv(NULL)
})

observeEvent(input$qc_labels_check_cell, {
  tab <- qc_labels_rv()
  tab$coder2_check[input$qc_labels_check_cell$row] <- input$qc_labels_check_cell$value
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
    tags$h4(sprintf("%s: %d sentences", tab$topic[i], tab$sentences[i])),
    tags$p(class = "qc-tip", tags$strong("Top words: "), tab$top_words[i]),
    tags$ol(class = "qc-units", lapply(examples[!is.na(examples)], tags$li))
  )
})

output$qc_labels_agreement <- renderUI({
  tab <- qc_labels_rv()
  req(tab)
  has_llm <- !is.na(tab$llm_label)
  checked <- tab$coder2_check %in% c("agree", "revise")
  if (!any(has_llm)) return(tags$p(class = "qc-tip", "Suggest labels, upload a coded file, or type a custom_label for each topic."))
  unit <- c(sentence = "sentences", paragraph = "paragraphs", document = "rows")[[input$analysis_unit %||% "sentence"]]
  labeled <- nzchar(tab$custom_label)
  theme_label <- dplyr::if_else(labeled, tab$custom_label, tab$llm_label)
  tags$p(class = "qc-tip",
         sprintf("Unit of analysis: %s. N is the number of %s in each topic.", unit, unit), tags$br(),
         sprintf("Coder 1 labeled %d of %d topics. %s %d themes.",
                 sum(labeled), nrow(tab),
                 if (any(checked)) sprintf("Coder 2 agreed with %d of %d checked labels.",
                                           sum(tab$coder2_check == "agree"), sum(checked))
                 else "Coder 2 has not checked labels.",
                 length(unique(theme_label[!is.na(theme_label) & nzchar(theme_label)]))))
})

output$qc_labels_download <- downloadHandler(
  filename = function() "topic-labels.xlsx",
  content = function(file) TextAnalysisR::write_label_workbook(qc_labels_rv(), file)
)

observeEvent(input$qc_labels_upload, {
  tab <- qc_labels_rv()
  req(tab)
  path <- input$qc_labels_upload$datapath
  sheet <- if ("topics" %in% readxl::excel_sheets(path)) "topics" else 1
  coded <- readxl::read_excel(path, sheet = sheet, col_types = "text")
  needed <- c("topic", "custom_label", "coder2_check", "coder2_note")
  if (!all(needed %in% names(coded))) {
    showNotification("The file needs topic, custom_label, coder2_check and coder2_note columns.",
                     type = "error", duration = 10)
    return()
  }
  row <- match(tab$topic, coded$topic)
  tab$llm_label <- dplyr::coalesce(tab$llm_label, coded$llm_label[row])
  tab$llm_definition <- dplyr::coalesce(tab$llm_definition, coded$llm_definition[row])
  tab$custom_label <- dplyr::coalesce(coded$custom_label[row], tab$custom_label)
  tab$coder2_check <- dplyr::coalesce(coded$coder2_check[row], "")
  tab$coder2_note <- dplyr::coalesce(coded$coder2_note[row], "")
  qc_labels_llm(tibble::tibble(group = tab$topic, label = tab$llm_label, definition = tab$llm_definition))
  qc_labels_rv(tab)
  qc_labels_confirm_rv(NULL)
  qc_labels_version(qc_labels_version() + 1L)
  showNotification(sprintf("Labels loaded for %d topics.", sum(!is.na(row))), type = "message", duration = 5)
})

observeEvent(input$qc_labels_confirm, {
  inp <- qc_label_inputs()
  tab <- qc_labels_rv()
  req(inp, tab)
  labeled <- nzchar(tab$custom_label)
  theme_label <- dplyr::if_else(labeled, tab$custom_label, tab$llm_label)
  theme <- theme_label[match(inp$topics, tab$topic)]
  keep <- !is.na(theme) & nzchar(theme)
  if (length(unique(theme[keep])) < 2) {
    showNotification("Give at least two topics a custom_label first.", type = "warning", duration = 7)
    return()
  }
  feature_sets <- list(`TF-IDF words` = TextAnalysisR::tfidf_features(inp$texts[keep], min_docfreq = 2),
                       `Embeddings` = inp$vectors[keep, , drop = FALSE])
  rows <- list()
  for (features in names(feature_sets)) {
    result <- tryCatch(
      TextAnalysisR::validate_categories(feature_sets[[features]], theme[keep], method = "glmnet",
                                         folds = 5, seed = 123),
      error = function(e) {
        showNotification(conditionMessage(e), type = "error", duration = 10)
        NULL
      })
    req(result)
    levels_use <- sort(unique(result$predictions$actual))
    theme_kappa <- psych::cohen.kappa(cbind(match(result$predictions$actual, levels_use),
                                            match(result$predictions$predicted, levels_use)))
    result$kappa <- theme_kappa$kappa
    result$kappa_ci <- theme_kappa$confid["unweighted kappa", c("lower", "upper")]
    result$features <- features
    rows[[features]] <- result
  }
  rows$majority <- max(table(theme[keep])) / sum(keep)
  qc_labels_confirm_rv(rows)
  checked <- sum(tab$coder2_check %in% c("agree", "revise"))
  summary_lines <- c(
    sprintf("Themes: %d", length(unique(theme[keep]))),
    sprintf("Coder 1: labeled %d of %d topics", sum(labeled), nrow(tab)),
    sprintf("Coder 2: checked %d of %d labels", checked, nrow(tab)),
    "",
    if (!all(labeled)) "Empty Custom Labels use the LLM label. Validate each one in Custom Label.",
    if (checked == 0) "Pick agree or revise in Coder 2 Check.")
  showModal(modalDialog(title = "Themes Confirmed",
                        tags$pre(class = "shiny-text-output", paste(summary_lines, collapse = "\n")),
                        easyClose = TRUE, footer = modalButton("Close")))
})

output$qc_labels_confirmation <- renderUI({
  rows <- qc_labels_confirm_rv()
  req(rows)
  words <- rows[["TF-IDF words"]]
  vectors <- rows[["Embeddings"]]
  overall <- data.frame(Features = c(words$features, vectors$features),
                        Sentences = c(words$overall$n_documents, vectors$overall$n_documents),
                        Themes = c(words$overall$n_categories, vectors$overall$n_categories),
                        Folds = c(words$overall$folds, vectors$overall$folds),
                        Accuracy = round(c(words$overall$accuracy, vectors$overall$accuracy), 2),
                        `Majority-class accuracy` = round(rows$majority, 2),
                        `Macro F1` = round(c(words$overall$macro_f1, vectors$overall$macro_f1), 2),
                        `Cohen's κ` = round(c(words$kappa, vectors$kappa), 2),
                        `κ 95% CI` = sprintf("[%.2f; %.2f]", c(words$kappa_ci[1], vectors$kappa_ci[1]),
                                             c(words$kappa_ci[2], vectors$kappa_ci[2])),
                        check.names = FALSE)
  by_theme <- merge(data.frame(Theme = words$by_category$category, Sentences = words$by_category$support,
                               `F1, words` = round(words$by_category$f1, 2), check.names = FALSE),
                    data.frame(Theme = vectors$by_category$category,
                               `F1, embeddings` = round(vectors$by_category$f1, 2), check.names = FALSE),
                    by = "Theme")
  by_theme <- by_theme[order(-by_theme$`F1, embeddings`), ]
  misclassified <- dplyr::bind_rows(words = words$predictions, embeddings = vectors$predictions, .id = "features") %>%
    dplyr::count(features, actual, predicted) %>%
    dplyr::mutate(share = round(100 * n / sum(n), 1), .by = c(features, actual)) %>%
    dplyr::filter(actual != predicted) %>%
    dplyr::slice_max(share, n = 1, by = c(features, actual)) %>%
    dplyr::summarize(`Misclassified as` = paste(predicted, collapse = "; "), `% of sentences` = dplyr::first(share),
                     .by = c(features, actual)) %>%
    dplyr::arrange(match(features, c("words", "embeddings"))) %>%
    tidyr::pivot_wider(names_from = features, values_from = c(`Misclassified as`, `% of sentences`),
                       names_glue = "{.value}, {features}", names_vary = "slowest") %>%
    dplyr::rename(Theme = actual) %>%
    dplyr::arrange(match(Theme, by_theme$Theme))
  tagList(
    tags$h4("Pattern Confirmation"),
    tags$p(class = "qc-tip",
           "Elastic-net classifier, 5-fold CV. Majority-class accuracy is what guessing the largest theme gives. Themes are listed from the highest to the lowest F1. Start rereading from the lowest, then keep, rename or merge."),
    DT::datatable(overall, rownames = FALSE, options = list(dom = "t", ordering = FALSE, scrollX = TRUE)),
    tags$br(),
    DT::datatable(by_theme, rownames = FALSE, options = list(pageLength = 25, dom = "tip")),
    tags$h4("Most Common Misclassification by Theme"),
    tags$p(class = "qc-tip",
           "The theme the classifier most often assigned instead, and the percent of the theme's sentences it did this for. Read both themes before you merge."),
    DT::datatable(misclassified, rownames = FALSE, options = list(pageLength = 25, dom = "tip", scrollX = TRUE))
  )
})

qc_themes_report <- reactive({
  inp <- qc_label_inputs()
  tab <- qc_labels_rv()
  req(inp, tab)
  row <- match(inp$topics, tab$topic)
  theme_label <- dplyr::if_else(nzchar(tab$custom_label), tab$custom_label, tab$llm_label)
  units <- tibble::tibble(unit_id = inp$ids, document = inp$documents,
                          topic = inp$topics, llm_label = tab$llm_label[row], theme = theme_label[row],
                          unit_text = inp$texts)
  theme_units <- dplyr::filter(units, !is.na(theme), nzchar(theme))
  if (nrow(theme_units) == 0) return(NULL)
  n_documents <- dplyr::n_distinct(units$document)
  themes_tab <- theme_units %>%
    dplyr::summarize(Topics = paste(unique(topic), collapse = ", "),
                     `LLM labels` = paste(unique(llm_label), collapse = "; "),
                     Sentences = dplyr::n(), Documents = dplyr::n_distinct(document), .by = theme) %>%
    dplyr::mutate(`% of documents` = 100 * Documents / n_documents) %>%
    dplyr::rename(Theme = theme) %>%
    dplyr::arrange(dplyr::desc(Sentences))

  unit_vectors <- inp$vectors / sqrt(rowSums(inp$vectors^2))
  theme_rows <- match(theme_units$unit_id, inp$ids)
  centroids <- rowsum(unit_vectors[theme_rows, , drop = FALSE], theme_units$theme)
  centroids <- centroids / sqrt(rowSums(centroids^2))
  theme_units$similarity <- rowSums(unit_vectors[theme_rows, , drop = FALSE] *
                                      centroids[theme_units$theme, , drop = FALSE])
  quotes_tab <- theme_units %>%
    dplyr::slice_max(similarity, n = 2, by = theme, with_ties = FALSE) %>%
    dplyr::transmute(Theme = theme, Document = document, Similarity = similarity, Quote = unit_text)

  doc_columns <- united_tbl()[as.integer(sub("^doc", "", theme_units$document)),
                              setdiff(names(united_tbl()), "united_texts")]
  sentences_tab <- dplyr::bind_cols(dplyr::select(theme_units, unit_id, document), doc_columns,
                                    dplyr::select(theme_units, topic, theme, unit_text))
  list(themes = themes_tab, quotes = quotes_tab, sentences = sentences_tab)
})

qc_themes_report_shown <- reactiveVal(FALSE)

observeEvent(input$qc_labels_report, {
  if (is.null(qc_themes_report())) {
    showNotification("Give the topics a Custom Label first.", type = "warning", duration = 7)
    return()
  }
  qc_themes_report_shown(TRUE)
})

output$qc_labels_report_view <- renderUI({
  req(qc_themes_report_shown())
  report <- qc_themes_report()
  req(report)
  tagList(
    tags$h4("Themes"),
    tags$p(class = "qc-tip",
           sprintf("Topics with the same Custom Label form one theme. Percent is out of %d documents.",
                   dplyr::n_distinct(qc_label_inputs()$documents))),
    DT::formatRound(DT::datatable(report$themes, rownames = FALSE,
                                  options = list(pageLength = 25, dom = "tip", scrollX = TRUE)), 6, 1),
    tags$br(),
    tags$h4("Representative Quotes"),
    tags$p(class = "qc-tip", "The two sentences closest to each theme's center in embedding space."),
    DT::formatRound(DT::datatable(report$quotes, rownames = FALSE,
                                  options = list(pageLength = 10, dom = "tip", scrollX = TRUE)), 3, 3)
  )
})

output$qc_labels_report_download <- downloadHandler(
  filename = function() "themes-report.xlsx",
  content = function(file) openxlsx::write.xlsx(qc_themes_report(), file)
)
