#' @title Code Co-occurrence
#'
#' @description
#' Counts, for each pair of codes, the units that carry both. The
#' c-coefficient is the overlap of the two codes' units, from 0 (never
#' together) to 1 (always together).
#'
#' @param assignments Table with `unit_id`, `code`, and `status`, such as
#'   `project$assignments`. Rows with status "human" or "ai-confirmed" count.
#'
#' @return A tibble with `code_a`, `code_b`, `n_both` (units with both codes),
#'   `n_a`, `n_b` (units with each code), and `c_coefficient`
#'   (`n_both / (n_a + n_b - n_both)`), sorted by `n_both`.
#'
#' @seealso [code_themes()] for units per theme, [code_saturation()] for the
#'   code accumulation curve.
#' @concept qualitative-coding
#' @export
code_cooccurrence <- function(assignments) {
  .require_columns(assignments, c("unit_id", "code", "status"), "assignments")
  keep <- assignments$status %in% c(.human_statuses, "ai-confirmed") & !is.na(assignments$code)
  coded <- unique(as.data.frame(assignments[keep, c("unit_id", "code")]))
  pairs <- merge(coded, coded, by = "unit_id", suffixes = c("_a", "_b"))
  pairs <- pairs[pairs$code_a < pairs$code_b, , drop = FALSE]
  out <- tibble::tibble(code_a = character(0), code_b = character(0), n_both = integer(0),
                        n_a = integer(0), n_b = integer(0), c_coefficient = numeric(0))
  if (nrow(pairs) == 0) return(out)
  counts <- stats::aggregate(list(n_both = pairs$unit_id),
                             by = list(code_a = pairs$code_a, code_b = pairs$code_b), FUN = length)
  units_per_code <- table(coded$code)
  out <- tibble::tibble(code_a = as.character(counts$code_a), code_b = as.character(counts$code_b),
                        n_both = as.integer(counts$n_both),
                        n_a = as.integer(units_per_code[as.character(counts$code_a)]),
                        n_b = as.integer(units_per_code[as.character(counts$code_b)]))
  out$c_coefficient <- out$n_both / (out$n_a + out$n_b - out$n_both)
  return(out[order(-out$n_both, -out$c_coefficient), ])
}
