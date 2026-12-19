.export_guid <- function(x) {
  h <- vapply(x, rlang::hash, character(1), USE.NAMES = FALSE)
  paste(substr(h, 1, 8), substr(h, 9, 12), substr(h, 13, 16), substr(h, 17, 20), substr(h, 21, 32), sep = "-")
}

#' @title Export a Coding Project for Other Coding Software
#'
#' @description
#' Writes the whole coding project as a `.qdpx` file for other qualitative
#' coding software. The file holds every document, the codebook with its themes as groups of codes, each confirmed
#' coding as a coded passage, and the memos as notes linked to their code or
#' unit. Human codes keep their passage; confirmed AI codes cover their whole
#' unit. IDs come from names and positions, so the same project always gets
#' the same IDs.
#'
#' @param project Project from [new_coding_project()] or [read_coding_project()].
#' @param texts Named character vector of documents; names are the `doc_id`
#'   values the project's units were cut from.
#' @param file Path of the `.qdpx` file to write.
#' @param unit Unit the project was coded in: "sentence", "paragraph", or
#'   "document", as given to [split_texts()].
#' @param name Project name shown in the importing software.
#'
#' @return The path, invisibly.
#'
#' @concept qualitative-coding
#' @export
export_project <- function(project, texts, file, unit = c("sentence", "paragraph", "document"),
                                name = "TextAnalysisR project") {
  unit <- match.arg(unit)
  rlang::check_installed("zip")
  docs <- stats::setNames(gsub("\r\n?", "\n", as.character(texts)), names(texts))
  units <- split_texts(docs, unit)
  cb <- project$codebook[!is.na(project$codebook$code) & nzchar(project$codebook$code), , drop = FALSE]
  if (nrow(cb) == 0) stop("project has no codes.", call. = FALSE)

  coded <- project$assignments
  coded <- coded[coded$status %in% c("human", "ai-confirmed") & coded$code %in% cb$code &
                   coded$unit_id %in% units$unit_id, , drop = FALSE]
  coded <- dplyr::distinct(coded, unit_id, start, end, code, coder, .keep_all = TRUE)
  hit <- match(coded$unit_id, units$unit_id)
  whole <- coded$status == "ai-confirmed" | is.na(coded$start)
  relative_start <- dplyr::if_else(whole, 1L, as.integer(coded$start))
  relative_end <- dplyr::if_else(whole, nchar(units$unit_text[hit]), as.integer(coded$end))
  coded$doc_id <- units$doc_id[hit]
  coded$from <- units$start[hit] + relative_start - 2L
  coded$to <- units$start[hit] + relative_end - 1L

  coders <- unique(c(project$coder, coded$coder))
  coders <- coders[!is.na(coders) & nzchar(coders)]
  user_guid <- stats::setNames(.export_guid(sprintf("user %s", coders)), coders)
  code_guid <- stats::setNames(.export_guid(cb$code), cb$code)

  memos <- project$memos
  memos <- memos[memos$target_type == "category" & memos$target_id %in% cb$code |
                   memos$target_type == "unit" & memos$target_id %in% units$unit_id, , drop = FALSE]
  memos$guid <- .export_guid(sprintf("memo %s %s", memos$memo_id, memos$text))
  memo_name <- sprintf("Memo on %s (round %s%s)", memos$target_id, memos$round,
                       dplyr::if_else(is.na(memos$stage), "", sprintf(", %s", memos$stage)))
  note_lines <- sprintf('    <Note guid="%s" name="%s"><PlainTextContent>%s</PlainTextContent></Note>',
                        memos$guid, htmltools::htmlEscape(memo_name, attribute = TRUE),
                        htmltools::htmlEscape(memos$text))

  definition <- dplyr::coalesce(as.character(cb$definition), "")
  example <- if ("example" %in% names(cb)) as.character(cb$example) else rep(NA_character_, nrow(cb))
  description <- dplyr::if_else(!is.na(example) & nzchar(example),
                                paste0(definition, "\nExample: ", example), definition)
  color <- if ("color" %in% names(cb)) as.character(cb$color) else rep(NA_character_, nrow(cb))
  color_attr <- dplyr::if_else(grepl("^#[0-9A-Fa-f]{6}$", color), sprintf(' color="%s"', color), "")
  code_memos <- memos[memos$target_type == "category", , drop = FALSE]
  code_ref_text <- sprintf('<NoteRef targetGUID="%s"/>', code_memos$guid)
  code_note_refs <- unname(tapply(code_ref_text, factor(code_memos$target_id, levels = cb$code),
                                  paste, collapse = ""))
  code_note_refs[is.na(code_note_refs)] <- ""
  code_lines <- sprintf('      <Code guid="%s" name="%s" isCodable="true"%s>%s%s</Code>',
                        code_guid, htmltools::htmlEscape(cb$code, attribute = TRUE), color_attr,
                        dplyr::if_else(nzchar(description),
                                       sprintf("<Description>%s</Description>", htmltools::htmlEscape(description)), ""),
                        code_note_refs)

  coded$selection <- sprintf(
    '      <PlainTextSelection guid="%s" name="%s" startPosition="%d" endPosition="%d" creatingUser="%s"><Coding guid="%s" creatingUser="%s"><CodeRef targetGUID="%s"/></Coding></PlainTextSelection>',
    .export_guid(sprintf("selection %s %s %d %d %s", coded$coder, coded$unit_id, coded$from, coded$to, coded$code)),
    htmltools::htmlEscape(coded$unit_id, attribute = TRUE), coded$from, coded$to,
    user_guid[coded$coder],
    .export_guid(sprintf("coding %s %s %d %d %s", coded$coder, coded$unit_id, coded$from, coded$to, coded$code)),
    user_guid[coded$coder], code_guid[coded$code])

  unit_memos <- memos[memos$target_type == "unit", , drop = FALSE]
  memo_hit <- match(unit_memos$target_id, units$unit_id)
  unit_memos$doc_id <- units$doc_id[memo_hit]
  unit_memos$selection <- sprintf(
    '      <PlainTextSelection guid="%s" name="%s" startPosition="%d" endPosition="%d"><NoteRef targetGUID="%s"/></PlainTextSelection>',
    .export_guid(sprintf("memo selection %s %s", unit_memos$memo_id, unit_memos$text)),
    htmltools::htmlEscape(unit_memos$target_id, attribute = TRUE),
    units$start[memo_hit] - 1L, units$end[memo_hit], unit_memos$guid)

  doc_ids <- names(docs)
  source_guid <- .export_guid(sprintf("source %s", doc_ids))
  selections <- c(coded$selection, unit_memos$selection)
  selection_doc <- c(coded$doc_id, unit_memos$doc_id)
  source_lines <- character(0)
  for (i in seq_along(doc_ids)) {
    source_lines <- c(source_lines,
                      sprintf('    <TextSource guid="%s" name="%s" plainTextPath="internal://%s.txt">',
                              source_guid[i], htmltools::htmlEscape(doc_ids[i], attribute = TRUE), source_guid[i]),
                      selections[selection_doc %in% doc_ids[i]],
                      "    </TextSource>")
  }

  theme <- if ("theme" %in% names(cb)) trimws(as.character(cb$theme)) else rep(NA_character_, nrow(cb))
  themes <- unique(theme[!is.na(theme) & nzchar(theme)])
  set_lines <- character(0)
  for (th in themes) {
    set_lines <- c(set_lines,
                   sprintf('    <Set guid="%s" name="%s">', .export_guid(paste("theme", th)),
                           htmltools::htmlEscape(th, attribute = TRUE)),
                   sprintf('      <MemberCode targetGUID="%s"/>', code_guid[theme %in% th]),
                   "    </Set>")
  }

  xml <- c('<?xml version="1.0" encoding="utf-8"?>',
           sprintf('<Project xmlns="urn:QDA-XML:project:1.0" name="%s" origin="TextAnalysisR %s" creationDateTime="%s">',
                   htmltools::htmlEscape(name, attribute = TRUE), utils::packageVersion("TextAnalysisR"),
                   format(Sys.time(), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")),
           if (length(coders)) c("  <Users>", sprintf('    <User guid="%s" name="%s"/>', user_guid,
                                                       htmltools::htmlEscape(coders, attribute = TRUE)), "  </Users>"),
           "  <CodeBook>", "    <Codes>", code_lines, "    </Codes>", "  </CodeBook>",
           "  <Sources>", source_lines, "  </Sources>",
           if (nrow(memos)) c("  <Notes>", note_lines, "  </Notes>"),
           if (length(set_lines)) c("  <Sets>", set_lines, "  </Sets>"),
           "</Project>")

  folder <- tempfile("qdpx")
  dir.create(file.path(folder, "sources"), recursive = TRUE)
  writeBin(charToRaw(enc2utf8(paste(xml, collapse = "\n"))), file.path(folder, "project.qde"))
  for (i in seq_along(doc_ids)) {
    writeBin(charToRaw(enc2utf8(docs[[i]])), file.path(folder, "sources", paste0(source_guid[i], ".txt")))
  }
  zip::zip(normalizePath(file, mustWork = FALSE), c("project.qde", "sources"), root = folder)
  unlink(folder, recursive = TRUE)
  invisible(file)
}
