#' @importFrom utils modifyList
#' @importFrom stats cor
NULL

# Text Preprocessing Functions
# Functions for data import, text preprocessing, and feature extraction

#' Get Available Document-Feature Matrix with Fallback
#'
#' @description Returns the first non-NULL DFM from a priority fallback chain.
#' Useful when multiple DFM processing stages exist and the most processed available version is needed.
#'
#' @param dfm_lemma Optional lemmatized DFM (highest priority)
#' @param dfm_outcome Optional preprocessed DFM (medium priority)
#' @param dfm_final Optional final processed DFM (medium-low priority)
#' @param dfm_init Optional initial DFM (lowest priority)
#'
#' @return The first non-NULL DFM from the priority chain, or NULL if all are NULL
#'
#' @details
#' Priority order (highest to lowest):
#' 1. dfm_lemma - Lemmatized tokens (most processed)
#' 2. dfm_outcome - Preprocessed tokens
#' 3. dfm_final - Final processed version
#' 4. dfm_init - Initial unprocessed tokens
#'
#' @concept preprocessing
#' @keywords internal
#' @export
#'
#' @examples
#' \donttest{
#'   dfm1 <- quanteda::dfm(quanteda::tokens("assistive technology supports learning"))
#'   result <- get_available_dfm(dfm_init = dfm1)
#' }
get_available_dfm <- function(dfm_lemma = NULL, dfm_outcome = NULL, dfm_final = NULL, dfm_init = NULL) {
  if (!is.null(dfm_lemma)) {
    return(dfm_lemma)
  }

  if (!is.null(dfm_outcome)) {
    return(dfm_outcome)
  }

  if (!is.null(dfm_final)) {
    return(dfm_final)
  }

  if (!is.null(dfm_init)) {
    return(dfm_init)
  }

  return(NULL)
}


#' Get Available Tokens with Fallback
#'
#' @description Returns the first non-NULL tokens object from a priority fallback chain.
#' Useful when multiple token processing stages exist and the most processed available version is needed.
#'
#' @param final_tokens Optional fully processed tokens (highest priority)
#' @param processed_tokens Optional partially processed tokens
#' @param preprocessed_tokens Optional early-stage preprocessed tokens
#' @param united_tbl Optional data frame with united_texts column (lowest priority, will be tokenized)
#'
#' @return The first non-NULL tokens from the priority chain, or NULL if all are NULL
#'
#' @details
#' Priority order (highest to lowest):
#' 1. final_tokens - Fully processed tokens
#' 2. processed_tokens - Partially processed tokens
#' 3. preprocessed_tokens - Early stage preprocessed tokens
#' 4. united_tbl - Raw text (will be tokenized if used)
#'
#' @concept preprocessing
#' @keywords internal
#' @export
#'
#' @examples
#' \donttest{
#'   toks <- quanteda::tokens("assistive technology supports learning")
#'   result <- get_available_tokens(processed_tokens = toks)
#' }
get_available_tokens <- function(final_tokens = NULL,
                                  processed_tokens = NULL,
                                  preprocessed_tokens = NULL,
                                  united_tbl = NULL) {
  tokens <- Find(Negate(is.null), list(final_tokens, processed_tokens, preprocessed_tokens))
  if (!is.null(tokens)) return(tokens)

  if (!is.null(united_tbl) && "united_texts" %in% names(united_tbl)) {
    toks <- quanteda::tokens(united_tbl$united_texts, what = "word")
    other_cols <- united_tbl[, !names(united_tbl) %in% "united_texts", drop = FALSE]
    if (ncol(other_cols) > 0) {
      quanteda::docvars(toks) <- other_cols
    }
    return(toks)
  }

  NULL
}

#' @title Detect a File's Text Encoding
#'
#' @description
#' Reads the byte-order mark, and falls back to a UTF-8 validity check, to pick
#' the encoding a file should be read with. Excel and several survey platforms
#' export UTF-16, which fails to read as UTF-8.
#'
#' @param path Path to a text file.
#'
#' @return One of "UTF-8", "UTF-16LE", "UTF-16BE", or "windows-1252".
#'
#' @seealso [to_utf8()] to repair strings already in memory.
#' @concept preprocessing
#' @export
sniff_encoding <- function(path) {
  raw <- readBin(path, "raw", n = 4L)
  bom <- list(c(0xEF, 0xBB, 0xBF), c(0xFF, 0xFE), c(0xFE, 0xFF))
  enc <- c("UTF-8", "UTF-16LE", "UTF-16BE")
  hit <- vapply(bom, function(b) identical(as.integer(raw[seq_along(b)]), b), logical(1))
  if (any(hit)) return(enc[which(hit)[1]])
  txt <- suppressWarnings(readChar(path, file.info(path)$size, useBytes = TRUE))
  if (!is.na(txt) && validUTF8(txt)) "UTF-8" else "windows-1252"
}

#' @keywords internal
.utf8_cols <- function(df) {
  chr <- vapply(df, is.character, logical(1))
  df[chr] <- lapply(df[chr], to_utf8)
  df
}

#' @keywords internal
.read_encoded <- function(path) {
  rlang::check_installed("readr")
  to_utf8(readr::read_lines(path, locale = readr::locale(encoding = sniff_encoding(path)),
                             progress = FALSE))
}

#' @title Repair Text to UTF-8
#'
#' @description
#' Re-encodes strings that are not valid UTF-8 and marks the result, so text
#' from a file read at the system codepage cannot reach the tokenizer as
#' undecodable bytes.
#'
#' @param x Character vector.
#'
#' @return A character vector, every element valid UTF-8. Bytes that cannot be
#'   decoded become the currency sign, which is visible rather than silent.
#'
#' @seealso [sniff_encoding()] to pick the encoding before reading.
#' @concept preprocessing
#' @export
to_utf8 <- function(x) {
  x <- as.character(x)
  bad <- !validUTF8(x)
  x[bad] <- iconv(x[bad], from = "", to = "UTF-8", sub = "\u00a4")
  x[is.na(x)] <- ""
  enc2utf8(x)
}

#' @keywords internal
.glyph_garbage_share <- function(x) {
  tok <- unlist(strsplit(paste(x, collapse = " "), "[[:space:]]+"))
  tok <- tok[nzchar(tok)]
  if (length(tok) == 0) return(1)
  junk <- grepl("[\u00a0-\u00ff]", tok) & grepl("[0-9]", tok)
  junk <- junk | !grepl("[[:alpha:]]{2,}", tok)
  mean(junk)
}

#' @keywords internal
.stop_unusable_pdf <- function(lines, filepath) {
  share <- .glyph_garbage_share(lines)
  if (share < 0.6) return(invisible(TRUE))
  stop(sprintf(
    "'%s' has no usable text layer: %.0f%% of extracted tokens are glyph codes rather than words. %s",
    basename(filepath), 100 * share,
    "Run OCR on the file, or export it with embedded text, then upload again."),
    call. = FALSE)
}

#' @keywords internal
.split_pdf_columns <- function(page) {
  lines <- strsplit(page, "\n", fixed = TRUE)[[1]]
  width <- nchar(lines)
  # the right column starts where a run of 3+ spaces ends, not where it begins
  right_start <- lapply(gregexpr("(?<=\\S) {3,}(?=\\S)", lines, perl = TRUE), function(g) {
    s <- as.integer(g) + attr(g, "match.length")
    s[s > 0]
  })
  long <- width > 40
  if (length(unlist(right_start[long])) == 0) return(page)
  gutter <- as.integer(names(which.max(table(unlist(right_start[long])))))
  near <- vapply(right_start, function(s) any(abs(s - gutter) <= 3), logical(1))
  median_width <- stats::median(width[nzchar(trimws(lines))])
  if (mean(near[long]) < 0.5 || gutter < 0.3 * median_width || gutter > 0.7 * median_width) return(page)
  # a line with no gap at the gutter spans the page and stays whole in the left half,
  # unless its leading spaces reach the gutter, which makes it right-column text only
  cut <- vapply(right_start, function(s) c(s[abs(s - gutter) <= 3], NA_integer_)[1], integer(1))
  indent <- attr(regexpr("^ *", lines), "match.length")
  cut[is.na(cut) & indent >= gutter - 4] <- 1L
  cut[is.na(cut)] <- width[is.na(cut)] + 1L
  paste(c(trimws(substr(lines, 1, cut - 1L), "right"), trimws(substr(lines, cut, width), "left")), collapse = "\n")
}

#' @keywords internal
.pdf_page_lines <- function(pages) {
  rlang::check_installed("stringi")
  # NFKC splits ligatures such as U+FB01; a line-end hyphen drops only when the joined word occurs elsewhere
  pages <- stringi::stri_trans_nfkc(vapply(pages, .split_pdf_columns, character(1), USE.NAMES = FALSE))
  hyphen_pattern <- "(\\p{L}*\\p{Ll})-\\n\\s*(\\p{Ll}+)"
  words <- unique(tolower(unlist(stringi::stri_extract_all_regex(
    stringi::stri_replace_all_regex(pages, hyphen_pattern, " "), "\\p{L}+"))))
  m <- gregexpr(hyphen_pattern, pages, perl = TRUE)
  regmatches(pages, m) <- lapply(regmatches(pages, m), function(hit) {
    parts <- matrix(stringi::stri_match_first_regex(hit, hyphen_pattern), ncol = 3)
    joined <- paste0(parts[, 2], parts[, 3])
    # a compound keeps its hyphen only when both halves are words of their own, as in evidence-based
    compound <- tolower(parts[, 2]) %in% words & tolower(parts[, 3]) %in% words
    as.character(ifelse(tolower(joined) %in% words | !compound, joined, paste0(parts[, 2], "-", parts[, 3])))
  })
  page_lines <- lapply(pages, function(page) trimws(strsplit(page, "\n")[[1]]))
  out <- data.frame(text = to_utf8(unlist(page_lines)),
                    page = rep(seq_along(page_lines), lengths(page_lines)),
                    stringsAsFactors = FALSE)
  out[out$text != "", , drop = FALSE]
}

#' @keywords internal
.pdf_rows <- function(lines, page_of, unit) {
  if (unit == "line") {
    return(data.frame(text = lines, page = page_of, page_end = page_of, stringsAsFactors = FALSE))
  }
  group <- if (unit == "page") page_of else rep(1L, length(lines))
  idx <- split(seq_along(lines), group)
  data.frame(text = vapply(idx, function(i) paste(lines[i], collapse = "\n"), character(1)),
             page = vapply(idx, function(i) min(page_of[i]), integer(1)),
             page_end = vapply(idx, function(i) max(page_of[i]), integer(1)),
             stringsAsFactors = FALSE, row.names = NULL)
}

#' @title Process Files
#'
#' @description
#' This function processes different types of files and text input based on the dataset choice.
#'
#' @param dataset_choice A character string indicating the dataset choice.
#' @param file_info A data frame containing file information with a column
#'   named 'filepath' (default: NULL).
#' @param text_input A character string containing text input (default: NULL).
#' @param pdf_unit How a PDF becomes rows: "line" (default, one row per text
#'   line), "page" (one row per page), or "document" (one row per file).
#'
#' @return A data frame containing the processed data. PDF rows carry `page`
#'   and `page_end`, the first and last PDF page of the row's text, so a coded
#'   quote stays traceable to its source page. Other formats have no page
#'   columns; combined with PDFs, their rows get `NA`. When several files are
#'   imported, each row carries a `file` column with the source file name
#'   (`file_info$name` when present, otherwise the base name of `filepath`),
#'   unless the file already has a `file` column. Two-column PDF pages are
#'   split at the column gutter and read left column first.
#'
#' @importFrom utils read.csv
#'
#' @concept preprocessing
#' @export
#'
#' @examples
#' if (interactive()) {
#'   mydata <- TextAnalysisR::SpecialEduTech
#'   mydata <- TextAnalysisR::import_files(dataset_choice = "Upload an Example Dataset")
#'   head(mydata)
#'
#'   xlsx_path <- system.file("extdata", "SpecialEduTech.xlsx",
#'                            package = "TextAnalysisR")
#'   file_info <- data.frame(filepath = xlsx_path)
#'   mydata <- TextAnalysisR::import_files(dataset_choice = "Upload Your File",
#'                                           file_info = file_info)
#'   head(mydata)
#'
#'
#'   text_input <- paste("Virtual manipulatives for algebra instruction",
#'                       "manipulatives mathematics learning disability",
#'                       "This study examined virtual manipulatives effects on",
#'                       "students with learning disabilities")
#'   mydata <- TextAnalysisR::import_files(dataset_choice = "Copy and Paste Text",
#'                                           text_input = text_input)
#'   head(mydata)
#' }
import_files <- function(dataset_choice, file_info = NULL, text_input = NULL,
                         pdf_unit = c("line", "page", "document")) {
  pdf_unit <- match.arg(pdf_unit)

  need_pkg <- function(pkg, ext) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
      stop("Reading ", ext, " files requires the '", pkg, "' package. ",
           "Install it with install.packages('", pkg, "').", call. = FALSE)
    }
  }

  if (dataset_choice == "Upload an Example Dataset") {
    data <- TextAnalysisR::SpecialEduTech
    data <- tibble::as_tibble(data)
  } else if (dataset_choice == "Copy and Paste Text") {
    if (is.null(text_input)) stop("No text provided")
    paragraphs <- strsplit(gsub("\r\n?", "\n", text_input), "\n[ \t]*\n+")
    data <- tibble::tibble(text = vapply(paragraphs, function(p) paste(.clean_text(p), collapse = "\n\n"), character(1)))
  } else if (dataset_choice == "Upload Your File") {
    if (is.null(file_info)) stop("No file provided")
    file_label <- basename(if ("name" %in% names(file_info)) file_info$name else file_info$filepath)

    data_list <- lapply(seq_len(nrow(file_info)), function(i) {
      filepath <- file_info$filepath[i]
      ext <- tolower(tools::file_ext(filepath))

      df <- tryCatch({
        if (ext %in% c("xlsx", "xls", "xlsm")) {
          need_pkg("readxl", "Excel")
          readxl::read_excel(filepath, col_names = TRUE)
        } else if (ext == "csv") {
          .utf8_cols(read.csv(filepath, header = TRUE, stringsAsFactors = FALSE,
                              fileEncoding = sub("^UTF-8$", "UTF-8-BOM", sniff_encoding(filepath))))
        } else if (ext == "pdf") {
          need_pkg("pdftools", "PDF")
          tryCatch({
            lines <- .pdf_page_lines(pdftools::pdf_text(filepath))
            .stop_unusable_pdf(lines$text, filepath)
            .pdf_rows(lines$text, lines$page, pdf_unit)
          }, error = function(e) {
            stop("Could not read PDF ", basename(filepath), ": ", e$message, call. = FALSE)
          })
        } else if (ext == "docx") {
          need_pkg("officer", "DOCX")
          doc <- officer::read_docx(filepath)
          doc_summary <- officer::docx_summary(doc)
          lines <- unlist(lapply(doc_summary$text, function(x) {
            trimws(unlist(strsplit(x, "\n")))
          }))
          lines <- lines[lines != ""]
          data.frame(text = lines, stringsAsFactors = FALSE)
        } else if (ext == "txt") {
          tryCatch({
            lines <- .read_encoded(filepath)
            lines <- trimws(lines)
            lines <- lines[lines != ""]
            data.frame(text = lines, stringsAsFactors = FALSE)
          }, error = function(e) {
            message("Error processing TXT file: ", filepath, ": ", e$message)
            data.frame(text = "", stringsAsFactors = FALSE)
          })
        } else {
          stop("Unsupported file extension: ", ext)
        }
      }, error = function(e) {
        message("Error processing file: ", filepath, ": ", e$message)
        NULL
      })

      if (is.null(df)) return(NULL)
      df[] <- lapply(df, function(col) if (is.character(col)) .clean_text(col) else col)
      df <- tibble::as_tibble(df)
      if (nrow(file_info) > 1 && !"file" %in% names(df)) df$file <- rep(file_label[i], nrow(df))
      df
    })

    data_list <- Filter(Negate(is.null), data_list)
    data <- dplyr::bind_rows(data_list)
  } else {
    stop("Unrecognized dataset_choice: ", dataset_choice)
  }

  return(data)
}


#' @title Remove Database Metadata Lines
#'
#' @description
#' Drops the header and trailer that database exports wrap around each document,
#' keeping the title and body. The header runs from the source name to the `Body`
#' marker; the trailer starts at `Classification`, `End of Document`, or the first
#' indexing field such as `Subject:` or `Load-Date:`. Scattered copyright, length,
#' byline, and dateline lines are dropped wherever they appear.
#'
#' Removal runs only when the text carries a news-export marker: a line that
#' is exactly `Body`, or starts with `Load-Date:` or `End of Document`. Without
#' one, a field-like line such as a table's `Notes:` leaves the text intact.
#'
#' @param df Data frame of ingested lines, one row per paragraph.
#' @param text_col Name of the text column.
#'
#' @return `df` with metadata rows removed, with a message giving the number of
#'   lines dropped. `df` is returned unchanged when no export marker is found,
#'   so text from other sources passes through.
#'
#' @concept preprocessing
#' @export
remove_metadata_lines <- function(df, text_col = "text") {
  if (!text_col %in% names(df) || nrow(df) == 0) return(df)

  lines <- trimws(as.character(df[[text_col]]))
  if (!any(grepl("^Body$|^Load-Date:|^End of Document", lines))) return(df)
  keep <- rep(TRUE, length(lines))

  fields <- paste0(
    "^(Load-Date|Language|Publication-Type|Journal Code|Subject|Industry|Person",
    "|Company|Organization|Geographic|Ticker|Distribution|Graphic|Highlight",
    "|Section|Byline|Length|Dateline|Notes|Series):"
  )

  body_start <- match("Body", lines)
  if (!is.na(body_start)) {
    keep[seq_len(body_start)] <- FALSE
    keep[1] <- TRUE
  }

  trailer <- which(lines %in% c("Classification", "End of Document") | grepl(fields, lines))
  trailer <- trailer[trailer > (if (is.na(body_start)) 0L else body_start)]
  if (length(trailer) > 0) keep[seq(min(trailer), length(lines))] <- FALSE

  keep <- keep &
    !grepl("^(Copyright|All Rights Reserved)", lines) &
    !grepl("^Page [0-9]+ of [0-9]+$", lines) &
    !grepl(fields, lines)

  if (any(!keep)) message(sprintf("Removed %d metadata line(s) from a news export.", sum(!keep)))
  df[keep, , drop = FALSE]
}


# Real HTML tags only, with attributes written as name="value"; text such as
# "a<b and c>d" is left alone.
.html_tag_pattern <- paste0(
  "</?(a|abbr|article|b|blockquote|body|br|caption|cite|code|del|div|em|figcaption",
  "|figure|font|footer|h[1-6]|head|header|hr|html|i|img|ins|li|link|mark|meta|nav",
  "|ol|p|pre|q|s|section|small|span|strong|style|sub|sup|table|tbody|td|th|thead",
  "|title|tr|u|ul)(\\s+[A-Za-z_:][-A-Za-z0-9_:.]*\\s*=\\s*(\"[^\"]*\"|'[^']*'|[^\\s\"'<>]+))*\\s*/?>"
)

# Curly punctuation destroyed at export time: U+FFFD re-encoded, leaving the
# literal sequence on disk. Nothing can decode it back, so normalize instead --
# apostrophe between letters, dropped elsewhere since quote direction is lost.
.clean_text <- function(x) {
  if (!length(x)) return(x)
  x <- .fix_broken_chars(x)
  x <- gsub("<(br|/p|/li|/ul|/ol|/div|/tr|/td|/h[1-6])\\b[^<>]*>", " ", x,
            ignore.case = TRUE, perl = TRUE)
  x <- gsub(.html_tag_pattern, "", x, ignore.case = TRUE, perl = TRUE)
  x <- gsub("&nbsp;|&#160;", " ", x, ignore.case = TRUE, perl = TRUE)
  x <- gsub("&#39;|&apos;|&rsquo;|&lsquo;", "'", x, perl = TRUE)
  x <- gsub("&quot;|&#34;|&ldquo;|&rdquo;", '"', x, perl = TRUE)
  x <- gsub("&lt;", "<", x, fixed = TRUE)
  x <- gsub("&gt;", ">", x, fixed = TRUE)
  x <- gsub("&amp;", "&", x, fixed = TRUE)
  gsub("[[:space:]]{2,}", " ", x)
}


#' @title Import a News-Database Export
#'
#' @description
#' Parses a LexisNexis-style export with `LexisNexisTools`, returning one row per
#' article with the body text separated from the headline, outlet, date, section,
#' and author. Headline and outlet stay as their own fields rather than entering
#' the body, so they can group or filter documents without inflating word counts.
#'
#' @param file_paths Character vector of export file paths (docx, txt, or pdf).
#' @param dedupe Logical; drop near-duplicate articles, which database exports
#'   carry when syndicated copy runs in several outlets.
#' @param threshold Similarity above which two articles count as duplicates.
#'
#' @return A data frame with `text`, `category`, `headline`, `newspaper`, `date`,
#'   `section`, and `author`, or NULL when nothing parses as an export.
#'
#' @concept preprocessing
#' @seealso [import_files()] for ordinary documents; [remove_metadata_lines()] for
#'   exports this cannot parse
#' @export
import_news_export <- function(file_paths, dedupe = FALSE, threshold = 0.99) {
  if (!requireNamespace("LexisNexisTools", quietly = TRUE)) {
    stop("Package 'LexisNexisTools' is required. Install it with install.packages('LexisNexisTools').")
  }

  parsed <- tryCatch(
    suppressWarnings(suppressMessages(
      LexisNexisTools::lnt_read(file_paths, verbose = FALSE)
    )),
    error = function(e) NULL
  )
  if (is.null(parsed)) return(NULL)

  meta <- as.data.frame(parsed@meta, stringsAsFactors = FALSE)
  arts <- as.data.frame(parsed@articles, stringsAsFactors = FALSE)
  if (nrow(arts) == 0) return(NULL)

  pick <- function(nm) if (nm %in% names(meta)) as.character(meta[[nm]]) else NA_character_

  out <- data.frame(
    text = .clean_text(trimws(arts$Article)),
    category = pick("Newspaper"),
    headline = .clean_text(pick("Headline")),
    newspaper = pick("Newspaper"),
    date = pick("Date"),
    section = pick("Section"),
    author = pick("Author"),
    stringsAsFactors = FALSE
  )
  out <- out[nzchar(out$text), , drop = FALSE]
  if (nrow(out) == 0) return(NULL)

  out$category[is.na(out$category) | !nzchar(out$category)] <- "Uploaded"

  if (isTRUE(dedupe)) out <- drop_duplicate_articles(out, threshold = threshold)

  out
}


#' @title Drop Duplicate Articles
#'
#' @description
#' Removes near-duplicate articles, which database exports carry whenever
#' syndicated copy runs in several outlets. Comparison is across the whole data
#' frame, so this runs after all files are combined; one file at a time can never
#' reveal a duplicate.
#'
#' @param df Data frame with one row per article.
#' @param text_col Name of the body text column.
#' @param date_col Name of the date column.
#' @param threshold Similarity above which two articles count as duplicates.
#'
#' @return `df` with later copies of each duplicated article removed. Returns `df`
#'   unchanged when it holds fewer than two rows or the comparison fails.
#'
#' @concept preprocessing
#' @seealso [import_news_export()], which calls this when `dedupe = TRUE`
#' @export
drop_duplicate_articles <- function(df, text_col = "text", date_col = "date",
                                    threshold = 0.99) {
  if (!requireNamespace("LexisNexisTools", quietly = TRUE)) {
    stop("Package 'LexisNexisTools' is required. Install it with install.packages('LexisNexisTools').")
  }
  if (is.null(df) || nrow(df) < 2 || !text_col %in% names(df)) return(df)

  dates <- if (date_col %in% names(df)) df[[date_col]] else rep("0", nrow(df))

  dup <- tryCatch(
    suppressWarnings(suppressMessages(
      LexisNexisTools::lnt_similarity(
        texts = df[[text_col]], dates = dates,
        threshold = threshold, verbose = FALSE
      )
    )),
    error = function(e) NULL
  )
  if (is.null(dup) || nrow(dup) == 0 || !"ID_duplicate" %in% names(dup)) return(df)

  keep <- setdiff(seq_len(nrow(df)), unique(stats::na.omit(dup$ID_duplicate)))
  if (length(keep) == 0) return(df)
  df[keep, , drop = FALSE]
}


#' @title Import Image Files as Text
#'
#' @description
#' Converts image files into text documents by sending each image to a vision
#' model and keeping the returned description and transcribed text as the
#' document body. One row per image.
#'
#' @param file_paths Character vector of image file paths.
#' @param provider Character: "openai" or "gemini".
#' @param model Character: vision model name; the provider default is used when NULL.
#' @param api_key Character: API key for the chosen provider.
#' @param prompt Character: instruction passed to the vision model. `NULL`
#'   (default) asks for a transcription of visible text followed by a
#'   description of any chart, diagram, table, or figure.
#' @param labels Character vector of document labels, defaulting to the file names.
#'
#' @return A tibble with `text` and `category` columns. Images the model could
#'   not describe are dropped.
#'
#' @concept preprocessing
#' @seealso [describe_image()] for the single-image call; [import_files()] for text formats
#' @export
import_images <- function(file_paths,
                          provider = "gemini",
                          model = NULL,
                          api_key = NULL,
                          prompt = NULL,
                          labels = NULL) {
  if (length(file_paths) == 0) {
    return(tibble::tibble(text = character(0), category = character(0)))
  }
  if (is.null(prompt)) {
    prompt <- paste("Transcribe all visible text in this image as plain text, with a blank line",
                    "between paragraphs. If the image contains a chart, diagram, table, or figure,",
                    "add one short description after the text. Use no headings, bullets, or markdown.")
  }

  if (is.null(labels)) labels <- basename(file_paths)

  mime <- c(png = "image/png", jpg = "image/jpeg", jpeg = "image/jpeg",
            webp = "image/webp", gif = "image/gif")

  if (!requireNamespace("jsonlite", quietly = TRUE)) {
    stop("Package 'jsonlite' is required. Install it with install.packages('jsonlite').")
  }

  rows <- lapply(seq_along(file_paths), function(i) {
    path <- file_paths[i]
    ext <- tolower(tools::file_ext(path))
    if (!ext %in% names(mime)) {
      message("Unsupported image extension: ", ext)
      return(NULL)
    }
    if (!file.exists(path)) return(NULL)

    encoded <- tryCatch(
      gsub("\\s", "", jsonlite::base64_enc(readBin(path, "raw", file.info(path)$size))),
      error = function(e) NULL
    )
    if (is.null(encoded)) return(NULL)

    desc <- describe_image(
      image_base64 = encoded,
      provider = provider,
      model = model,
      api_key = api_key,
      prompt = prompt,
      mime_type = mime[[ext]]
    )
    if (is.null(desc) || !nzchar(trimws(desc))) return(NULL)

    tibble::tibble(text = trimws(desc), category = labels[i])
  })

  dplyr::bind_rows(Filter(Negate(is.null), rows))
}


#' Render PDF Pages to Base64 PNG
#'
#' @description
#' Renders each page of a PDF as a PNG image and returns base64-encoded strings.
#' Uses pdftools (R-native, no Python required).
#'
#' @param file_path Character string path to PDF file
#' @param dpi Numeric, rendering resolution (default: 150)
#' @param pages Integer page numbers to render; all pages when NULL
#'
#' @return List of base64-encoded PNG strings named by page number
#' @keywords internal
render_pdf_pages_to_base64 <- function(file_path, dpi = 150, pages = NULL) {
  if (!requireNamespace("pdftools", quietly = TRUE)) {
    stop("pdftools package required for PDF rendering")
  }

  if (is.null(pages)) pages <- seq_len(pdftools::pdf_info(file_path)$pages)
  if (length(pages) == 0) return(list())

  rendered <- lapply(pages, function(i) {
    tmp <- tempfile(fileext = ".png")
    on.exit(unlink(tmp), add = TRUE)
    tryCatch({
      pdftools::pdf_convert(file_path, format = "png", pages = i,
                            dpi = dpi, filenames = tmp, verbose = FALSE)
      gsub("\\s", "", jsonlite::base64_enc(readBin(tmp, "raw", file.info(tmp)$size)))
    }, error = function(e) NULL)
  })
  names(rendered) <- pages
  Filter(Negate(is.null), rendered)
}


# pages with 500 or fewer characters of text go to the vision model, at most max_pages
.describe_pdf_pages <- function(file_path, text_pages, provider, model, api_key, max_pages = 50) {
  sparse <- which(nchar(trimws(text_pages)) <= 500)
  if (length(sparse) > max_pages) {
    message(sprintf("%d pages have little text; describing the first %d.", length(sparse), max_pages))
    sparse <- utils::head(sparse, max_pages)
  }
  images <- render_pdf_pages_to_base64(file_path, pages = sparse)
  desc <- vapply(images, function(img) {
    describe_image(image_base64 = img, provider = provider, model = model, api_key = api_key) %||% NA_character_
  }, character(1))
  if (length(desc) > 0 && all(is.na(desc))) {
    warning("The vision model returned no page descriptions; check the API key and quota.", call. = FALSE)
  }
  desc <- desc[!is.na(desc)]
  attr(desc, "attempted") <- length(images)
  desc
}


.extract_multimodal_pdf <- function(file_path, vision_provider,
                                    vision_model, api_key,
                                    describe_images) {
  if (is.null(vision_model)) {
    vision_model <- switch(vision_provider,
      "openai" = "gpt-6-luna",
      "gemini" = "gemini-3.8-flash",
      "gemini-3.8-flash"
    )
  }

  text_pages <- tryCatch(pdftools::pdf_text(file_path), error = function(e) character(0))

  image_descriptions <- if (describe_images) {
    .describe_pdf_pages(file_path, text_pages, vision_provider, vision_model, api_key)
  } else character(0)
  num_described <- length(image_descriptions)

  # model output stays one labeled row per page, apart from the source text
  lines <- .pdf_page_lines(text_pages)
  if (num_described > 0) {
    described <- data.frame(text = sprintf("[AI-generated page description] %s", trimws(image_descriptions)),
                            page = as.integer(names(image_descriptions)), stringsAsFactors = FALSE)
    lines <- rbind(lines, described)
    lines <- lines[order(lines$page), , drop = FALSE]
  }

  list(
    success = TRUE,
    data = lines,
    type = "multimodal",
    method = "multimodal",
    message = paste("Extracted text and", num_described, "page descriptions"),
    num_images = num_described,
    num_attempted = attr(image_descriptions, "attempted") %||% 0L,
    vision_provider = vision_provider
  )
}

.extract_r_pdf <- function(file_path) {
  if (!requireNamespace("pdftools", quietly = TRUE)) {
    stop("pdftools package required")
  }

  lines <- .pdf_page_lines(pdftools::pdf_text(file_path))

  if (nrow(lines) == 0) {
    stop("No extractable text found")
  }

  .stop_unusable_pdf(lines$text, file_path)

  list(
    success = TRUE,
    data = lines,
    type = "text",
    method = "r",
    message = paste("R extraction: Extracted", nrow(lines), "lines")
  )
}

#' @title Process PDF File (Unified Entry Point)
#'
#' @description
#' Unified PDF processing:
#' 1. Multimodal (R-native pdftools + Vision LLM) if enabled
#' 2. R pdftools text extraction as fallback
#'
#' Pages with 500 or fewer characters of extracted text (up to 50) are rendered
#' and uploaded to the vision provider (OpenAI or Google). Check that the
#' provider is allowed for data under IRB or consent limits. Descriptions are
#' marked `[AI-generated page description]` to keep them apart from source text.
#'
#' @param file_path Character string path to PDF file
#' @param use_multimodal Logical, enable multimodal extraction
#' @param vision_provider Character, "openai" or "gemini"
#' @param vision_model Character, model name
#' @param api_key Character, API key (if using openai/gemini)
#' @param describe_images Logical, generate image descriptions
#'
#' @return List: success, data, type, method, message
#'
#' @concept preprocessing
#' @seealso [import_files()] for the generic file-loading entry point; [describe_image()] for standalone image captioning
#' @export
process_pdf_unified <- function(file_path,
                                use_multimodal = FALSE,
                                vision_provider = "gemini",
                                vision_model = NULL,
                                api_key = NULL,
                                describe_images = TRUE) {

  if (!file.exists(file_path)) {
    return(list(success = FALSE, data = NULL, type = "error",
                method = "none", message = "File not found"))
  }

  if (use_multimodal) {
    prereq_check <- check_multimodal_prerequisites(
      vision_provider = vision_provider,
      vision_model = vision_model,
      api_key = api_key
    )

    if (!prereq_check$ready) {
      return(list(
        success = FALSE,
        data = NULL,
        type = "prerequisite_error",
        method = "multimodal",
        message = prereq_check$instructions,
        missing = prereq_check$missing
      ))
    }

    result <- tryCatch(
      .extract_multimodal_pdf(file_path, vision_provider, vision_model,
                              api_key, describe_images),
      error = function(e) list(
        success = FALSE,
        type = "extraction_error",
        message = paste("Multimodal extraction failed:", e$message)
      )
    )

    if (result$success) return(result)

    return(list(
      success = FALSE,
      data = NULL,
      type = "extraction_error",
      method = "multimodal",
      message = paste0(
        "Multimodal extraction encountered an error.\n\n",
        "Error: ", result$message
      )
    ))
  }

  tryCatch(
    .extract_r_pdf(file_path),
    error = function(e) {
      list(success = FALSE, data = NULL, type = "error", method = "none",
           message = paste("PDF extraction failed:", e$message))
    }
  )
}



#' @title Unite Text Columns
#'
#' @description
#' This function unites specified text columns in a data frame into a single
#' column named "united_texts" while retaining the original columns. Two
#' blank lines separate the columns, so [split_texts()] never joins two of them.
#'
#' @param df A data frame that contains text data.
#' @param listed_vars A character vector of column names to be united into
#'   "united_texts".
#'
#' @return A data frame with a new column "united_texts" created by uniting
#'   the specified variables.
#'
#' @concept preprocessing
#' @seealso [prep_texts()] to tokenize and clean the united text; [import_files()] to load source data first
#' @export
#'
#' @examples
#' \donttest{
#'   mydata <- TextAnalysisR::SpecialEduTech
#'
#'   united_tbl <- TextAnalysisR::unite_cols(
#'     mydata,
#'     listed_vars = c("title", "keyword", "abstract")
#'   )
#'   print(united_tbl)
#' }
unite_cols <- function(df, listed_vars) {
  united_texts_tbl <- df %>%
    dplyr::select(all_of(unname(listed_vars))) %>%
    dplyr::mutate(dplyr::across(dplyr::everything(), ~ tidyr::replace_na(as.character(.x), ""))) %>%
    tidyr::unite(col = "united_texts", sep = "\u0002", remove = FALSE) %>%
    dplyr::mutate(united_texts = gsub("[ \t]*\r?\n([ \t]*\r?\n)+[ \t]*", "\u0001", united_texts),
                  united_texts = gsub("\\s+", " ", united_texts),
                  united_texts = gsub("[ \u0001]*\u0002[ \u0001\u0002]*", "\n\n\n", united_texts),
                  united_texts = trimws(gsub("\u0001", "\n\n", united_texts, fixed = TRUE)))

  docvar_tbl <- df %>%
    dplyr::select(-all_of(unname(listed_vars)))

  united_tbl <- dplyr::bind_cols(united_texts_tbl, docvar_tbl)

  return(united_tbl)
}


#' Mask Names and Contact Details
#'
#' @description
#' Replaces email addresses, phone numbers, ID numbers, and names written after
#' "named" or "name is" with placeholders. Optional; the original text is not
#' changed elsewhere, so keep the unmasked column if it is needed. Automatic
#' masking misses names written on their own, so check the text as well.
#'
#' @param x A character vector.
#'
#' @return The masked character vector, with an attribute `"masked"`: a named
#'   integer vector counting the replacements of each kind.
#'
#' @concept preprocessing
#' @seealso [unite_cols()]
#' @export
#'
#' @examples
#' masked <- mask_personal_info(c("Email jo@school.org", "A student named Maria Lopez"))
#' masked
#' attr(masked, "masked")
mask_personal_info <- function(x) {
  rules <- list(
    email = c("[[:alnum:]._%+-]+@[[:alnum:].-]+\\.[[:alpha:]]{2,}", "[EMAIL]"),
    id = c("\\b[0-9]{3}-[0-9]{2}-[0-9]{4}\\b", "[ID]"),
    phone = c("(\\+?1[ .-]?)?\\(?\\b[0-9]{3}\\)?[ .-][0-9]{3}[ .-][0-9]{4}\\b", "[PHONE]"),
    name = c("\\b([Nn]amed|[Nn]ame is|[Nn]ame:)\\s+[A-Z][a-z]+(\\s+[A-Z][a-z]+)?", "\\1 [NAME]")
  )
  out <- as.character(x)
  counts <- integer(0)
  for (kind in names(rules)) {
    hits <- gregexpr(rules[[kind]][1], out, perl = TRUE)
    counts[kind] <- sum(vapply(hits, function(h) sum(h > 0), integer(1)), na.rm = TRUE)
    out <- gsub(rules[[kind]][1], rules[[kind]][2], out, perl = TRUE)
  }
  attr(out, "masked") <- counts
  out
}


#' @keywords internal
.normalize_math_notation <- function(x) {
  out <- as.character(x)
  if (length(out) == 0) return(out)
  na <- is.na(out)
  out[na] <- ""
  out <- gsub("\\\\frac\\{([^{}]+)\\}\\{([^{}]+)\\}", "\\1/\\2", out, perl = TRUE)
  out <- gsub("\\\\sqrt\\{([^{}]+)\\}", "sqrt(\\1)", out, perl = TRUE)
  out <- gsub("\\^\\{(\\w+)\\}", "^\\1", out, perl = TRUE)
  out <- gsub("\\^\\((\\w+)\\)", "^\\1", out, perl = TRUE)
  out <- gsub("\\\\times|\u00d7", "*", out, perl = TRUE)
  out <- gsub("\\\\cdot", "*", out, perl = TRUE)
  out <- gsub("\\\\div|\u00f7", "/", out, perl = TRUE)
  out <- gsub("\\\\leq|\u2264", "<=", out, perl = TRUE)
  out <- gsub("\\\\geq|\u2265", ">=", out, perl = TRUE)
  out <- gsub("\\\\neq|\u2260", "!=", out, perl = TRUE)
  out <- gsub("\\\\pm|\u00b1", "+/-", out, perl = TRUE)
  out <- gsub("\\\\([a-zA-Z]+)", "\\1", out, perl = TRUE)
  out[na] <- NA_character_
  out
}

#' @keywords internal
.math_operator_phrases <- c("> =", "< =", "! =", "= =", "+ / -")

#' @title Preprocess Text Data
#'
#' @description
#' Preprocesses text data following the complete workflow implemented in the Shiny application:
#' - Constructing a corpus from united texts
#' - Tokenizing text into words with configurable options
#' - Converting to lowercase with acronym preservation option
#' - Applying character length filtering
#' - Optional multi-word expression detection and compound term creation
#' - Stopword removal and lemmatization capabilities
#'
#' This function serves as the foundation for all subsequent text analysis workflows.
#'
#' @param united_tbl A data frame that contains text data.
#' @param text_field The name of the column that contains the text data.
#' @param min_char The minimum number of characters for a token to be included (default: 2).
#' @param lowercase Logical; convert all tokens to lowercase (default: TRUE). Recommended for most text analysis tasks.
#' @param remove_punct Logical; remove punctuation from the text (default: TRUE).
#' @param remove_symbols Logical; remove symbols from the text (default: TRUE).
#' @param remove_numbers Logical; remove numbers from the text (default: TRUE).
#' @param remove_url Logical; remove URLs from the text (default: TRUE).
#' @param remove_separators Logical; remove separators from the text (default: TRUE).
#' @param split_hyphens Logical; split hyphenated words into separate tokens (default: TRUE).
#' @param split_tags Logical; split tags into separate tokens (default: TRUE).
#' @param include_docvars Logical; include document variables in the tokens object (default: TRUE).
#' @param keep_acronyms Logical; keep acronyms in the text (default: FALSE).
#' @param padding Logical; add padding to the tokens object (default: FALSE).
#' @param remove_stopwords Logical; remove stopwords from the text (default: FALSE).
#' @param stopwords_source Character; source for stopwords, e.g., "snowball", "stopwords-iso" (default: "snowball").
#' @param stopwords_language Character; language for stopwords (default: "en").
#' @param custom_stopwords Character vector; additional words to remove (default: NULL).
#' @param custom_valuetype Character; valuetype for custom_stopwords pattern matching, one of "glob", "regex", or "fixed" (default: "glob").
#' @param math_mode Logical; if \code{TRUE}, preserve math content (numbers, operators, symbols, and single-character tokens such as labels and units) by forcing \code{remove_punct}, \code{remove_symbols}, and \code{remove_numbers} all to \code{FALSE} and \code{min_char} to \code{1}, then strip only sentence-end punctuation such as periods, commas, question marks, exclamation marks, colons, semicolons, quotation marks, em dashes, and en dashes; parentheses, brackets, and braces are kept. Any explicitly supplied \code{min_char} is overridden. Use for math or STEM corpora where operators, numerals, one-letter labels ("angle A"), and one-letter units ("5 m") carry meaning (default: FALSE).
#' @param verbose Logical; print verbose output (default: FALSE).
#' @param ... Additional arguments passed to \code{quanteda::tokens}.
#'
#' @return A \code{tokens} object that contains the preprocessed text data.
#'
#' @import quanteda
#'
#' @concept preprocessing
#' @seealso [unite_cols()] to combine text columns first; [lemmatize_tokens()] to reduce words to base form (e.g., running -> run); `quanteda::dfm()` to build a document-feature matrix from the result
#' @export
#'
#' @examples
#' \donttest{
#' mydata <- TextAnalysisR::SpecialEduTech
#'
#' united_tbl <- TextAnalysisR::unite_cols(
#'   mydata,
#'   listed_vars = c("title", "keyword", "abstract")
#' )
#'
#' tokens <- TextAnalysisR::prep_texts(united_tbl,
#'                                          text_field = "united_texts",
#'                                          min_char = 2,
#'                                          lowercase = TRUE,
#'                                          remove_punct = TRUE,
#'                                          remove_symbols = TRUE,
#'                                          remove_numbers = TRUE,
#'                                          remove_url = TRUE,
#'                                          remove_separators = TRUE,
#'                                          split_hyphens = TRUE,
#'                                          split_tags = TRUE,
#'                                          include_docvars = TRUE,
#'                                          keep_acronyms = FALSE,
#'                                          padding = FALSE,
#'                                          verbose = FALSE)
#' print(tokens)
#' }

prep_texts <- function(united_tbl,
                             text_field = "united_texts",
                             min_char = 2,
                             lowercase = TRUE,
                             remove_punct = TRUE,
                             remove_symbols = TRUE,
                             remove_numbers = TRUE,
                             remove_url = TRUE,
                             remove_separators = TRUE,
                             split_hyphens = TRUE,
                             split_tags = TRUE,
                             include_docvars = TRUE,
                             keep_acronyms = FALSE,
                             padding = FALSE,
                             remove_stopwords = FALSE,
                             stopwords_source = "snowball",
                             stopwords_language = "en",
                             custom_stopwords = NULL,
                             custom_valuetype = "glob",
                             math_mode = FALSE,
                             verbose = FALSE,
                             ...) {

  if (math_mode) {
    remove_punct   <- FALSE
    remove_symbols <- FALSE
    remove_numbers <- FALSE
    min_char       <- 1L
    if (text_field %in% names(united_tbl)) {
      united_tbl[[text_field]] <- .normalize_math_notation(united_tbl[[text_field]])
    }
  }

  start_time <- Sys.time()

  tryCatch({
    if (verbose) message("Creating corpus...")
    united_tbl[[text_field]] <- to_utf8(united_tbl[[text_field]])
    corp <- quanteda::corpus(united_tbl, text_field = text_field)

    if (verbose) message("Tokenizing texts...")
    toks <- quanteda::tokens(corp,
                   what = "word",
                   remove_punct = remove_punct,
                   remove_symbols = remove_symbols,
                   remove_numbers = remove_numbers,
                   remove_url = remove_url,
                   remove_separators = remove_separators,
                   split_hyphens = split_hyphens,
                   split_tags = split_tags,
                   include_docvars = include_docvars,
                   padding = padding,
                   verbose = verbose,
                   ...)

    if (lowercase) {
      if (verbose) message("Converting to lowercase...")
      toks <- quanteda::tokens_tolower(toks, keep_acronyms = keep_acronyms)
    }

    if (verbose) message("Applying minimum character filter...")
    tokens <- quanteda::tokens_select(toks,
                                      min_nchar = min_char,
                                      verbose = FALSE)

    if (remove_stopwords) {
      if (!requireNamespace("stopwords", quietly = TRUE)) {
        stop("Package 'stopwords' is required for stopword removal. Install with: install.packages('stopwords')")
      }
      if (verbose) message("Removing stopwords (", stopwords_language, ", ", stopwords_source, ")...")
      sw <- stopwords::stopwords(stopwords_language, source = stopwords_source)
      tokens <- quanteda::tokens_remove(tokens, pattern = sw, verbose = FALSE)
    }

    if (!is.null(custom_stopwords) && length(custom_stopwords) > 0) {
      if (verbose) message("Removing custom stopwords (", length(custom_stopwords), " words)...")
      tokens <- quanteda::tokens_remove(tokens, pattern = custom_stopwords,
                                        valuetype = custom_valuetype, verbose = FALSE)
    }

    if (math_mode) {
      if (verbose) message("Math mode: rejoining multi-character operators...")
      tokens <- quanteda::tokens_compound(
        tokens, pattern = quanteda::phrase(.math_operator_phrases),
        concatenator = "", join = FALSE)

      if (verbose) message("Math mode: stripping sentence-end punctuation (keeping operators and grouping)...")
      sentence_punct <- c(".", ",", "?", "!", ":", ";",
                          "\"", "'", "`", "''", "``", "...",
                          "\u2014", "\u2013")
      tokens <- quanteda::tokens_remove(tokens, pattern = sentence_punct,
                                        valuetype = "fixed", verbose = FALSE)
    }

    processing_time <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))

    if (verbose) {
      message("Text preprocessing completed in ", round(processing_time, 2), " seconds")
      message("Processed ", quanteda::ndoc(tokens), " documents with ",
              sum(quanteda::ntoken(tokens)), " total tokens")
    }

    return(tokens)

  }, error = function(e) {
    stop("Error in text preprocessing: ", e$message)
  })
}


#' Lemmatize Tokens with Batch Processing
#'
#' @description
#' Converts tokens to their lemmatized forms using spaCy, with batch processing
#' to handle large document collections without timeout issues.
#'
#' @param tokens A quanteda tokens object to lemmatize.
#' @param batch_size Integer; number of documents to process per batch (default: 50).
#' @param model Character; spaCy model to use (default: "en_core_web_sm").
#' @param verbose Logical; print progress messages (default: TRUE).
#'
#' @return A quanteda tokens object containing lemmatized tokens, in the
#'   original document order and with the original document variables.
#'
#' @details
#' Uses spaCy for linguistic lemmatization producing proper dictionary forms
#' (e.g., "studies" -> "study", "better" -> "good").
#' Batch processing prevents timeout errors with large document collections.
#' If any batch fails, the function stops rather than returning a shorter corpus.
#'
#' @concept preprocessing
#' @export
#'
#' @examples
#' if (interactive()) {
#' tokens <- quanteda::tokens(c("The studies showed better results"))
#' lemmatized <- lemmatize_tokens(tokens, batch_size = 50)
#' }
lemmatize_tokens <- function(tokens,
                             batch_size = 50,
                             model = "en_core_web_sm",
                             verbose = TRUE) {

  if (!inherits(tokens, "tokens")) {
    stop("Input must be a quanteda tokens object")
  }

  texts <- sapply(tokens, paste, collapse = " ")
  doc_names <- names(texts)
  n_docs <- length(texts)

  if (n_docs == 0) {
    if (verbose) message("No documents to process")
    return(tokens)
  }

  start_time <- Sys.time()
  all_lemmas <- list()
  n_batches <- ceiling(n_docs / batch_size)

  for (i in seq_len(n_batches)) {
    start_idx <- (i - 1) * batch_size + 1
    end_idx <- min(i * batch_size, n_docs)

    if (verbose) {
      message(sprintf("Lemmatizing batch %d/%d (documents %d-%d)...",
                      i, n_batches, start_idx, end_idx))
    }

    batch_texts <- texts[start_idx:end_idx]
    batch_names <- doc_names[start_idx:end_idx]

    tryCatch({
      parsed <- spacy_parse_full(batch_texts, pos = FALSE, tag = FALSE,
                                 lemma = TRUE, entity = FALSE, model = model)

      for (j in seq_along(batch_names)) {
        doc_id <- batch_names[j]
        doc_lemmas <- parsed$lemma[parsed$doc_id == doc_id]
        all_lemmas[[doc_id]] <- doc_lemmas
      }
    }, error = function(e) {
      # a skipped batch would silently shrink the corpus and misalign document variables
      stop(sprintf("Lemmatization failed in batch %d (documents %d-%d): %s",
                   i, start_idx, end_idx, conditionMessage(e)), call. = FALSE)
    })
  }

  lemmatized_tokens <- quanteda::as.tokens(all_lemmas[doc_names])
  quanteda::docvars(lemmatized_tokens) <- quanteda::docvars(tokens)

  if (verbose) {
    processing_time <- difftime(Sys.time(), start_time, units = "secs")
    message(sprintf("Lemmatization completed in %.2f seconds (%d documents)",
                    as.numeric(processing_time), n_docs))
  }

  return(lemmatized_tokens)
}


#' Extract Text from PDF
#'
#' @description
#' Extracts text content from a PDF file using pdftools package.
#'
#' @param file_path Character string path to PDF file
#'
#' @return Data frame with columns: page (integer), text (character)
#'   Returns NULL if extraction fails or PDF is empty
#'
#' @details
#' Uses `pdftools::pdf_text()` to extract text from each page.
#' Preserves page structure and cleans whitespace.
#' Works best with text-based PDFs (not scanned images).
#'
#' @concept pdf
#' @keywords internal
#'
extract_text_from_pdf <- function(file_path) {
  if (!requireNamespace("pdftools", quietly = TRUE)) {
    stop("Package 'pdftools' is required. Install it with: install.packages('pdftools')")
  }

  tryCatch({
    text_pages <- pdftools::pdf_text(file_path)

    if (length(text_pages) == 0) {
      message("PDF file is empty or contains no extractable text")
      return(NULL)
    }

    .stop_unusable_pdf(text_pages, file_path)

    text_pages <- trimws(text_pages)
    text_pages <- gsub("\\s+", " ", text_pages)

    non_empty_pages <- which(nchar(text_pages) > 0)

    if (length(non_empty_pages) == 0) {
      message("PDF contains no readable text")
      return(NULL)
    }

    df <- data.frame(
      page = seq_along(text_pages),
      text = text_pages,
      stringsAsFactors = FALSE
    )

    df <- df[nchar(df$text) > 0, ]

    attr(df, "pdf_type") <- "text"
    attr(df, "total_pages") <- length(text_pages)
    attr(df, "file_name") <- basename(file_path)

    return(df)
  }, error = function(e) {
    warning(paste("Error extracting text from PDF:", e$message))
    return(NULL)
  })
}


#' Detect PDF Content Type
#'
#' @description
#' Analyzes PDF to determine if it contains readable text.
#'
#' @param file_path Character string path to PDF file
#'
#' @return Character string: "text" or "unknown"
#'
#' @details
#' Attempts text extraction using pdftools. Returns "text" if successful,
#' or "unknown" if extraction fails or PDF is empty.
#'
#' For table extraction from PDFs, use \code{\link{extract_tables_from_pdf_py}}.
#'
#' @concept pdf
#' @export
#'
#' @examples
#' \donttest{
#' if (interactive()) {
#'   content_type <- detect_pdf_content_type(file.choose())
#'   print(content_type)
#' }
#' }
detect_pdf_content_type <- function(file_path) {
  if (requireNamespace("pdftools", quietly = TRUE)) {
    pages <- tryCatch({
      pdftools::pdf_text(file_path)
    }, error = function(e) NULL)

    if (!is.null(pages) && length(pages) > 0) {
      if (nchar(trimws(paste(pages, collapse = " "))) > 50 &&
          .glyph_garbage_share(pages) < 0.6) {
        return("text")
      }
    }
  }

  return("unknown")
}


#' Process PDF File
#'
#' @description
#' Main function to process PDF files - extracts text content using pdftools.
#' For table extraction, use \code{\link{process_pdf_file_py}}.
#'
#' @param file_path Character string path to PDF file
#' @param content_type Character string: "auto" or "text" (default: "auto")
#'
#' @return List with:
#'   - data: Data frame with extracted content
#'   - type: Character string indicating content type ("text" or "error")
#'   - success: Logical indicating success
#'   - message: Character string with status message
#'
#' @details
#' This function extracts text content from PDFs using pdftools package.
#' Works best with text-based PDFs (not scanned images).
#'
#' For PDFs containing tables or complex layouts, use the Python-based
#' \code{\link{process_pdf_file_py}} which provides better table extraction.
#'
#' @concept pdf
#' @keywords internal
#'
process_pdf_file <- function(file_path, content_type = "auto") {
  if (!file.exists(file_path)) {
    return(list(
      data = NULL,
      type = "error",
      success = FALSE,
      message = "File not found"
    ))
  }

  data <- extract_text_from_pdf(file_path)

  if (!is.null(data)) {
    return(list(
      data = data,
      type = "text",
      success = TRUE,
      message = paste("Successfully extracted text from", nrow(data), "pages")
    ))
  }

  return(list(
    data = NULL,
    type = "error",
    success = FALSE,
    message = "Could not extract content from PDF. File may be password-protected, corrupted, or scanned without OCR."
  ))
}



#' Extract Text from PDF using Python
#'
#' @description
#' Extracts text content from a PDF file using pdfplumber (Python).
#' No Java required - uses Python environment.
#'
#' @param file_path Character string path to PDF file
#' @param envname Character string, name of Python virtual environment
#'   (default: "textanalysisr-env")
#'
#' @return Data frame with columns: page (integer), text (character)
#'   Returns NULL if extraction fails or PDF is empty
#'
#' @details
#' Uses pdfplumber Python library through reticulate.
#' Requires Python environment setup. See \code{setup_python_env()}.
#'
#' @concept pdf
#' @keywords internal
#'
extract_text_from_pdf_py <- function(file_path, envname = NULL) {
  .ensure_python("pdfplumber", envname)

  tryCatch({
    pdf_module <- reticulate::import_from_path(
      "pdf_extraction",
      path = system.file("python", package = "TextAnalysisR")
    )

    result <- pdf_module$extract_text_from_pdf(file_path)

    if (!result$success) {
      message(result$message)
      return(NULL)
    }

    df <- do.call(rbind, lapply(result$data, as.data.frame))
    df$page <- as.integer(df$page)
    df$text <- as.character(df$text)

    attr(df, "pdf_type") <- "text"
    attr(df, "total_pages") <- result$total_pages
    attr(df, "file_name") <- basename(file_path)

    return(df)

  }, error = function(e) {
    warning(paste("Error extracting text from PDF:", e$message))
    return(NULL)
  })
}


#' Extract Tables from PDF using Python
#'
#' @description
#' Extracts tabular data from PDF using pdfplumber (Python).
#' No Java required - pure Python solution.
#'
#' @param file_path Character string path to PDF file
#' @param pages Integer vector of page numbers to process (NULL = all pages)
#' @param envname Character string, name of Python virtual environment
#'   (default: "textanalysisr-env")
#'
#' @return Data frame with extracted table data
#'   Returns NULL if no tables found or extraction fails
#'
#' @details
#' Uses pdfplumber Python library through reticulate.
#' Works with complex table layouts without Java dependency.
#'
#' @concept pdf
#' @keywords internal
#' @export
#'
#' @examples
#' if (interactive()) {
#' setup_python_env()
#'
#' pdf_path <- "path/to/table_document.pdf"
#' table_data <- extract_tables_from_pdf_py(pdf_path)
#' head(table_data)
#' }
extract_tables_from_pdf_py <- function(file_path, pages = NULL, envname = NULL) {
  .ensure_python("pdfplumber", envname)

  tryCatch({
    pdf_module <- reticulate::import_from_path(
      "pdf_extraction",
      path = system.file("python", package = "TextAnalysisR")
    )

    pages_list <- if (!is.null(pages)) as.list(as.integer(pages)) else NULL

    result <- pdf_module$extract_tables_from_pdf(file_path, pages = pages_list)

    if (!result$success) {
      message(result$message)
      return(NULL)
    }

    df <- as.data.frame(result$data, stringsAsFactors = FALSE)

    if (nrow(df) == 0) {
      message("Table extraction resulted in empty data frame")
      return(NULL)
    }

    attr(df, "pdf_type") <- "tabular"
    attr(df, "file_name") <- basename(file_path)
    attr(df, "num_tables") <- result$num_tables

    return(df)

  }, error = function(e) {
    warning(paste("Error extracting tables from PDF:", e$message))
    return(NULL)
  })
}


#' Detect PDF Content Type using Python
#'
#' @description
#' Analyzes PDF to determine if it contains primarily tabular data or text.
#'
#' @param file_path Character string path to PDF file
#' @param envname Character string, name of Python virtual environment
#'   (default: "textanalysisr-env")
#'
#' @return Character string: "tabular", "text", or "unknown"
#'
#' @concept pdf
#' @keywords internal
#' @export
#'
#' @examples
#' if (interactive()) {
#' setup_python_env()
#'
#' pdf_path <- "path/to/document.pdf"
#' content_type <- detect_pdf_content_type_py(pdf_path)
#' print(content_type)
#' }
detect_pdf_content_type_py <- function(file_path, envname = NULL) {
  ok <- tryCatch({ .ensure_python("pdfplumber", envname); TRUE }, error = function(e) FALSE)
  if (!ok) return("unknown")

  tryCatch({
    pdf_module <- reticulate::import_from_path(
      "pdf_extraction",
      path = system.file("python", package = "TextAnalysisR")
    )

    result <- pdf_module$detect_pdf_content_type(file_path)

    return(result$content_type)

  }, error = function(e) {
    return("unknown")
  })
}


#' Process PDF File using Python
#'
#' @description
#' Main function to process PDF files using pdfplumber (Python).
#' Automatically detects content type and extracts data accordingly.
#' No Java required.
#'
#' @param file_path Character string path to PDF file
#' @param content_type Character string: "auto", "text", or "tabular"
#'   If "auto", will detect content type automatically
#' @param envname Character string, name of Python virtual environment
#'   (default: "textanalysisr-env")
#'
#' @return List with:
#'   - data: Data frame with extracted content
#'   - type: Character string indicating content type
#'   - success: Logical indicating success
#'   - message: Character string with status message
#'
#' @details
#' This function uses Python's pdfplumber library which:
#' - Handles both text and tables
#' - No Java dependency
#' - Better accuracy than tabulizer for complex tables
#' - Uses TextAnalysisR Python environment
#'
#' @concept pdf
#' @keywords internal
#'
process_pdf_file_py <- function(file_path, content_type = "auto", envname = NULL) {
  if (!file.exists(file_path)) {
    return(list(data = NULL, type = "error", success = FALSE, message = "File not found"))
  }

  ok <- tryCatch({ .ensure_python("pdfplumber", envname); TRUE }, error = function(e) e$message)
  if (!isTRUE(ok)) {
    return(list(data = NULL, type = "error", success = FALSE, message = as.character(ok)))
  }

  tryCatch({
    pdf_module <- reticulate::import_from_path(
      "pdf_extraction",
      path = system.file("python", package = "TextAnalysisR")
    )

    result <- pdf_module$process_pdf_file(file_path, content_type = content_type)

    if (!result$success) {
      return(list(
        data = NULL,
        type = result$type,
        success = FALSE,
        message = result$message
      ))
    }

    if (result$type == "tabular") {
      df <- as.data.frame(result$data, stringsAsFactors = FALSE)
    } else {
      df <- do.call(rbind, lapply(result$data, as.data.frame))
      df$page <- as.integer(df$page)
      df$text <- as.character(df$text)

      if (!"category" %in% names(df)) {
        df$category <- "Uploaded"
      }
    }

    return(list(
      data = df,
      type = result$type,
      success = TRUE,
      message = result$message
    ))

  }, error = function(e) {
    return(list(
      data = NULL,
      type = "error",
      success = FALSE,
      message = paste("Error processing PDF:", e$message)
    ))
  })
}




#' Check Multimodal Prerequisites
#'
#' @description
#' Checks all prerequisites for multimodal PDF extraction.
#' Uses R-native pdftools for rendering (no Python required).
#'
#' @param vision_provider Character: "openai" or "gemini"
#' @param vision_model Character: Model name (optional)
#' @param api_key Character: API key for OpenAI/Gemini
#' @param envname Character: Kept for backward compatibility, ignored
#'
#' @return List with:
#'   - ready: Logical - TRUE if all prerequisites met
#'   - missing: Character vector of missing components
#'   - instructions: Character - Detailed setup instructions
#'   - details: List with component-specific status
#'
#' @keywords internal
check_multimodal_prerequisites <- function(
  vision_provider = "gemini",
  vision_model = NULL,
  api_key = NULL,
  envname = "textanalysisr-env"
) {
  missing <- character(0)
  details <- list()
  instructions <- character(0)

  pdftools_ok <- requireNamespace("pdftools", quietly = TRUE)
  if (!pdftools_ok) {
    missing <- c(missing, "pdftools package")
    instructions <- c(instructions,
      "pdftools package required.\nInstall: install.packages('pdftools')"
    )
  }
  details$pdftools <- list(available = pdftools_ok)

  if (vision_provider == "openai") {
    if (is.null(api_key) || nchar(api_key) == 0) {
      missing <- c(missing, "OpenAI API key")
      instructions <- c(instructions, .missing_api_key_message("openai", "shiny"))
    }
    details$openai <- list(api_key_provided = !is.null(api_key) && nchar(api_key) > 0)

  } else if (vision_provider == "gemini") {
    if (is.null(api_key) || nchar(api_key) == 0) {
      missing <- c(missing, "Gemini API key")
      instructions <- c(instructions, .missing_api_key_message("gemini", "shiny"))
    }
    details$gemini <- list(api_key_provided = !is.null(api_key) && nchar(api_key) > 0)
  }

  ready <- length(missing) == 0

  if (!ready) {
    full_instructions <- paste0(
      "Multimodal extraction requires:\n\n",
      paste(paste0(seq_along(instructions), ". ", instructions), collapse = "\n\n")
    )
  } else {
    full_instructions <- "All prerequisites met"
  }

  return(list(
    ready = ready,
    missing = missing,
    instructions = full_instructions,
    details = details
  ))
}
#' Extract PDF with Multimodal Analysis
#'
#' @description
#' Extract both text and visual content from PDFs using R-native pdftools
#' and vision LLM APIs. No Python required.
#'
#' Pages with 500 or fewer characters of extracted text (up to 50) are rendered
#' and uploaded to the vision provider (OpenAI or Google). Check that the
#' provider is allowed for data under IRB or consent limits. Descriptions are
#' marked `[AI-generated page description]` to keep them apart from source text.
#'
#' @param file_path Character string path to PDF file
#' @param vision_provider Character: "openai" or "gemini" (default)
#' @param vision_model Character: Model name
#'   - For OpenAI: "gpt-6-luna"
#'   - For Gemini: "gemini-3.8-flash", "gemini-3.5-flash-lite"
#' @param api_key Character: API key (required for openai/gemini providers)
#' @param describe_images Logical: Convert page images to text descriptions (default: TRUE)
#' @param envname Character: Kept for backward compatibility, ignored
#'
#' @return List with:
#'   - success: Logical
#'   - combined_text: Character string with all content for text analysis
#'   - text_content: List of text chunks
#'   - image_descriptions: List of image descriptions
#'   - num_images: Integer count of described pages
#'   - vision_provider: Character indicating provider used
#'   - message: Character status message
#'
#' @details
#' **Workflow:**
#' 1. Extracts text using pdftools (R-native)
#' 2. Renders each page as an image
#' 3. Sends sparse-text pages to vision LLM for description
#' 4. Merges text + descriptions into a single text corpus
#'
#' @concept pdf
#' @keywords internal
#'
extract_pdf_multimodal <- function(
  file_path,
  vision_provider = "gemini",
  vision_model = NULL,
  api_key = NULL,
  describe_images = TRUE,
  envname = "textanalysisr-env"
) {
  if (!file.exists(file_path)) {
    return(list(success = FALSE, message = "File not found"))
  }

  if (is.null(vision_model)) {
    vision_model <- switch(vision_provider,
      "openai" = "gpt-6-luna",
      "gemini" = "gemini-3.8-flash",
      "gemini-3.8-flash"
    )
  }

  if (vision_provider == "openai") {
    if (is.null(api_key) || !nzchar(api_key)) {
      return(list(success = FALSE, message = .missing_api_key_message("openai", "shiny")))
    }
  } else if (vision_provider == "gemini") {
    if (is.null(api_key) || !nzchar(api_key)) {
      return(list(success = FALSE, message = .missing_api_key_message("gemini", "shiny")))
    }
  }

  tryCatch({
    text_pages <- pdftools::pdf_text(file_path)
    text_content <- list(paste(trimws(text_pages), collapse = "\n\n"))

    image_descriptions <- if (describe_images) {
      as.list(sprintf("[AI-generated page description] %s",
                      .describe_pdf_pages(file_path, text_pages, vision_provider, vision_model, api_key)))
    } else list()
    num_described <- length(image_descriptions)

    combined_text <- paste(trimws(text_pages), collapse = "\n\n")
    if (length(image_descriptions) > 0) {
      combined_text <- paste0(combined_text, "\n\n", paste(image_descriptions, collapse = "\n\n"))
    }

    return(list(
      success = TRUE,
      text_content = text_content,
      image_descriptions = image_descriptions,
      combined_text = combined_text,
      total_pages = length(text_pages),
      num_images = num_described,
      vision_provider = vision_provider,
      message = paste("Extracted text and", num_described, "page descriptions")
    ))

  }, error = function(e) {
    return(list(success = FALSE, message = paste("Error:", e$message)))
  })
}


#' Smart PDF Extraction with Auto-Detection
#'
#' @description
#' Extracts text and visual content from PDFs using R-native pdftools
#' and vision LLM APIs. Routes directly to multimodal extraction.
#'
#' @param file_path Character string path to PDF file
#' @param doc_type Character: "auto" (default), "academic", or "general" (kept for compatibility)
#' @param vision_provider Character: "openai" or "gemini" (default)
#' @param vision_model Character: Model name for vision analysis
#' @param api_key Character: API key for cloud providers
#' @param envname Character: Kept for backward compatibility, ignored
#'
#' @return List with extracted content ready for text analysis
#'
#' @concept pdf
#' @keywords internal
#'
extract_pdf_smart <- function(
  file_path,
  doc_type = "auto",
  vision_provider = "gemini",
  vision_model = NULL,
  api_key = NULL,
  envname = "textanalysisr-env"
) {
  if (!file.exists(file_path)) {
    return(list(success = FALSE, message = "File not found"))
  }

  extract_pdf_multimodal(
    file_path = file_path,
    vision_provider = vision_provider,
    vision_model = vision_model,
    api_key = api_key,
    describe_images = TRUE
  )
}


#' Check Vision Model Availability
#'
#' @description
#' Check if required vision models are available for multimodal processing.
#'
#' @param provider Character: "openai" or "gemini"
#' @param api_key Character: API key (for OpenAI/Gemini)
#'
#' @return List with availability status and recommendations
#'
#' @concept pdf
#' @keywords internal
#' @export
#'
#' @examples
#' \donttest{
#' status <- check_vision_models("openai", api_key = Sys.getenv("OPENAI_API_KEY"))
#' status <- check_vision_models("gemini", api_key = Sys.getenv("GEMINI_API_KEY"))
#' }
check_vision_models <- function(provider = "gemini", api_key = NULL) {
  if (provider == "openai") {
    if (is.null(api_key) || !nzchar(api_key)) {
      return(list(available = FALSE, message = "OpenAI API key required"))
    }

    valid <- nchar(api_key) > 20 && grepl("^sk-", api_key)
    return(list(
      available = valid,
      message = if (valid) "API key format valid" else "Invalid API key format"
    ))

  } else if (provider == "gemini") {
    if (is.null(api_key) || !nzchar(api_key)) {
      return(list(available = FALSE, message = "Gemini API key required"))
    }

    valid <- nchar(api_key) > 10
    return(list(
      available = valid,
      message = if (valid) "API key provided" else "Invalid API key"
    ))
  }

  return(list(
    available = FALSE,
    message = paste("Unknown provider:", provider)
  ))
}

#' @title Detect Corpus Language From Stopword Overlap
#'
#' @description
#' Scores texts against snowball stopword lists and ranks candidate languages by
#' the share of tokens matching each list. Uses only the `stopwords` package, so
#' no language-detection dependency is added. Accuracy is good for European
#' languages given a few hundred tokens, and poor for very short texts or
#' languages absent from snowball; treat the result as a suggestion.
#'
#' @param texts Character vector of documents.
#' @param languages Candidate language codes. NULL (default) uses all snowball languages.
#' @param sample_n Maximum documents to sample (default 200).
#' @param seed Seed for sampling.
#'
#' @return A tibble of `language` and `score` (share of tokens matching that
#'   language's stopwords), ranked best first, or `NULL` when no tokens are
#'   found. Ties and low scores mean the corpus language is unclear.
#'
#' @seealso [prep_texts()] for the `stopwords_language` argument this informs.
#' @concept preprocessing
#' @export
detect_language <- function(texts,
                            languages = NULL,
                            sample_n = 200, seed = 123) {
  if (!requireNamespace("stopwords", quietly = TRUE)) {
    stop("Package 'stopwords' is required. Install it with install.packages('stopwords').", call. = FALSE)
  }
  languages <- languages %||% stopwords::stopwords_getlanguages("snowball")
  texts <- as.character(texts)
  texts <- texts[!is.na(texts) & nzchar(trimws(texts))]
  if (length(texts) == 0) return(NULL)
  if (length(texts) > sample_n) {
    texts <- withr::with_seed(seed, sample(texts, sample_n))
  }
  toks <- unlist(strsplit(tolower(paste(texts, collapse = " ")), "[^[:alpha:]']+"))
  toks <- toks[nzchar(toks)]
  if (length(toks) == 0) return(NULL)

  scores <- vapply(languages, function(lg) {
    sw <- tryCatch(stopwords::stopwords(lg, source = "snowball"), error = function(e) NULL)
    if (is.null(sw)) return(NA_real_)
    mean(toks %in% tolower(sw))
  }, numeric(1))

  out <- tibble::tibble(language = languages, score = unname(scores))
  out <- out[!is.na(out$score), , drop = FALSE]
  out[order(-out$score), , drop = FALSE]
}

#' @title Detect Corpus Language With an LLM
#'
#' @description
#' Identifies the dominant language of a text sample by asking an LLM (OpenAI
#' or Gemini) to pick one name from a candidate list. More accurate than
#' [detect_language()] on short texts, mixed-language corpora, or languages
#' with sparse snowball stopword coverage, at the cost of an API call.
#'
#' @param texts Character vector of documents.
#' @param languages Named character vector of candidate languages (name =
#'   display name, value = language code), e.g. `c(English = "en", French =
#'   "fr")`.
#' @param provider One of `"auto"`, `"openai"`, `"gemini"`, `"ollama"` (local). `"auto"` picks
#'   whichever of `OPENAI_API_KEY` / `GEMINI_API_KEY` is set, or the key
#'   implied by `api_key`'s prefix.
#' @param model Model name (default depends on provider).
#' @param api_key API key; falls back to the provider's environment variable.
#' @param sample_n Maximum documents to sample for the prompt (default 200).
#' @param seed Seed for sampling.
#' @param verbose Logical, print status messages (default TRUE).
#'
#' @return A one-row tibble with `language` (code) and `provider`, or `NULL`
#'   when no provider/key is available or the response doesn't match a
#'   candidate.
#'
#' @seealso [detect_language()] for the local, no-API alternative; [call_llm_api()] for the direct provider call.
#' @concept preprocessing
#' @concept ai
#' @export
#'
#' @examples
#' if (interactive()) {
#' detect_language_llm(
#'   c("Bonjour, comment allez-vous?", "Je suis ravi de vous rencontrer."),
#'   languages = c(English = "en", French = "fr", Spanish = "es"),
#'   provider = "openai",
#'   api_key = Sys.getenv("OPENAI_API_KEY")
#' )
#' }
detect_language_llm <- function(texts,
                                 languages,
                                 provider = c("auto", "openai", "gemini", "ollama"),
                                 model = NULL,
                                 api_key = NULL,
                                 sample_n = 200,
                                 seed = 123,
                                 verbose = TRUE) {
  provider <- match.arg(provider)

  texts <- as.character(texts)
  texts <- texts[!is.na(texts) & nzchar(trimws(texts))]
  if (length(texts) == 0) return(NULL)
  if (length(texts) > sample_n) {
    texts <- withr::with_seed(seed, sample(texts, sample_n))
  }
  sample_text <- substr(paste(texts, collapse = " "), 1, 2000)

  provider <- .auto_provider(provider, api_key)
  if (is.na(provider)) {
    if (verbose) message("No AI provider available. Set OPENAI_API_KEY or GEMINI_API_KEY, or use provider = \"ollama\".")
    return(NULL)
  }

  setup <- .resolve_llm_setup(
    provider, model, api_key,
    defaults = list(openai = "gpt-6-luna", gemini = "gemini-3.5-flash-lite"),
    strict_validate = TRUE
  )
  if (is.null(setup)) return(NULL)
  model <- setup$model
  api_key <- setup$api_key

  prompt <- paste0(
    "Identify the dominant language of the text sample below. Respond with ONLY ",
    "one language name from this list, exactly as written, nothing else: ",
    paste(names(languages), collapse = ", "), ".\n\nText sample:\n", sample_text
  )

  if (verbose) message("Detecting corpus language using ", provider, " (", model, ")...")

  response_text <- tryCatch(
    call_llm_api(
      provider = provider,
      system_prompt = "You are a precise language identification assistant. Respond with only the language name, no punctuation or explanation.",
      user_prompt = prompt,
      model = model,
      temperature = 0,
      max_tokens = 10,
      api_key = api_key
    ),
    error = function(e) {
      if (verbose) message("Language detection failed: ", e$message)
      NULL
    }
  )
  if (is.null(response_text) || !nzchar(trimws(response_text))) return(NULL)

  detected <- trimws(response_text)
  match_idx <- which(tolower(names(languages)) == tolower(detected))
  if (length(match_idx) == 0) {
    match_idx <- which(vapply(names(languages), function(nm) grepl(nm, detected, ignore.case = TRUE), logical(1)))
  }
  if (length(match_idx) == 0) {
    if (verbose) message("Response did not match a candidate language: ", detected)
    return(NULL)
  }

  tibble::tibble(language = unname(languages[match_idx[1]]), provider = provider, model = model)
}

#' @keywords internal
.fix_broken_chars <- function(x) {
  broken <- "(\u00ef\u00bf(\u00bd|1\u20442)|\ufffd)+"
  x <- gsub(paste0("(*UCP)(?<=[[:alnum:]])", broken, "(?=[[:alnum:]])"), "'", x, perl = TRUE)
  return(gsub(broken, "", x, perl = TRUE))
}
