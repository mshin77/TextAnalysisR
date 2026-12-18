#' @keywords internal
.ruling_columns <- function() {
  return(tibble::tibble(
    round = integer(0),
    group = character(0),
    n = integer(0),
    verdict = character(0),
    merge_with = character(0),
    label = character(0),
    definition = character(0),
    own_label = character(0),
    own_definition = character(0),
    draft_label = character(0),
    draft_definition = character(0),
    coder = character(0),
    timestamp = as.POSIXct(character(0)),
    stage = character(0)))
}

#' @keywords internal
.read_columns <- function() {
  return(tibble::tibble(
    unit_id = character(0),
    round = integer(0),
    step = character(0),
    coder = character(0),
    timestamp = as.POSIXct(character(0))))
}

#' @keywords internal
.unit_norm <- function(embeddings) {
  x <- as.matrix(embeddings)
  return(x / pmax(sqrt(rowSums(x^2)), .Machine$double.eps))
}

#' @keywords internal
.ruling_ids <- function(embeddings, unit_ids) {
  ids <- if (!is.null(unit_ids)) unit_ids else rownames(embeddings)
  if (is.null(ids)) ids <- as.character(seq_len(nrow(embeddings)))
  return(as.character(ids))
}

#' @keywords internal
.split_candidates <- function(x, min_size, max_parts, seed) {
  distinct <- nrow(unique(round(x, 10)))
  if (nrow(x) < 2 * min_size || distinct < 2) return(list())
  top <- max(2, min(max_parts, floor(nrow(x) / min_size), distinct))
  fits <- withr::with_seed(seed, lapply(2:top, function(parts) {
    tryCatch(stats::kmeans(x, centers = parts, nstart = 10)$cluster, error = function(e) NULL)
  }))
  return(Filter(function(p) !is.null(p) && min(table(p)) >= min_size, fits))
}

#' @keywords internal
.draw_clusters <- function(ids, open, clusters, n, seed) {
  if (length(clusters) != length(ids) || anyNA(clusters)) {
    stop("clusters must have one non-missing value per unit_ids.", call. = FALSE)
  }
  key <- as.character(clusters)
  unread <- tapply(open, key, all)
  pool <- withr::with_seed(seed, sample(names(unread)[unread]))
  sizes <- cumsum(as.vector(table(key)[pool]))
  if (length(pool) == 0 || max(sizes) < n) {
    warning(sum(key %in% pool), " units in unread clusters; the holdout takes all of them.", call. = FALSE)
    return(ids[key %in% pool])
  }
  take <- pool[seq_len(which.min(abs(sizes - n)))]
  return(ids[key %in% take])
}

#' @keywords internal
.cosine_silhouette <- function(x, parts) {
  d <- 1 - tcrossprod(x)
  s <- vapply(seq_len(nrow(x)), function(i) {
    own <- parts == parts[i]
    a <- if (sum(own) > 1) sum(d[i, own]) / (sum(own) - 1) else 0
    b <- min(vapply(setdiff(unique(parts), parts[i]),
                    function(k) mean(d[i, parts == k]), numeric(1)))
    if (max(a, b) == 0) 0 else (b - a) / max(a, b)
  }, numeric(1))
  return(mean(s))
}

#' @title Evidence for Ruling on Each Group
#'
#' @description
#' Summarizes each group from an unsupervised grouping for a researcher to rule
#' on: how tightly its units sit around their center (coherence), which other
#' group sits closest and how close (separation), units drawn at random inside
#' the group, its furthest member, and the closest group's units that fit this
#' group best. Random draws rather than the most central units are shown,
#' because the center is a biased sample of a group.
#'
#' @param embeddings Numeric matrix, one row per unit.
#' @param groups Group label per unit. `NA`, `0`, and `"0"` mark units no group
#'   holds and are left out.
#' @param unit_ids Unit identifiers. Defaults to `rownames(embeddings)`, then
#'   row positions.
#' @param n_random Units drawn at random inside each group.
#' @param n_neighbor Units shown from the closest group.
#' @param hide Unit identifiers never shown as evidence, such as a drawn
#'   holdout. They still count toward coherence and separation.
#' @param seed Seed for the random draws.
#'
#' @return A tibble with one row per group: `group`, `n`, `coherence`,
#'   `nearest`, `separation`, and list columns `random_units`,
#'   `boundary_unit`, and `neighbor_units` holding unit identifiers.
#'   Separation above coherence raises the question of a merge; the units
#'   answer it.
#'
#' @seealso [apply_ruling()] to act on the verdicts.
#' @concept qualitative-coding
#' @export
group_evidence <- function(embeddings, groups, unit_ids = NULL,
                           n_random = 3, n_neighbor = 2, hide = NULL, seed = 2026) {
  x <- .unit_norm(embeddings)
  ids <- .ruling_ids(embeddings, unit_ids)
  g <- as.character(groups)
  if (length(g) != nrow(x) || length(ids) != nrow(x)) {
    stop("groups and unit_ids must have one entry per row of embeddings.", call. = FALSE)
  }
  held <- !is.na(g) & g != "0"
  keys <- sort(unique(g[held]))
  if (length(keys) < 2) stop("At least two groups are required.", call. = FALSE)
  centers <- t(vapply(keys, function(k) colMeans(x[held & g == k, , drop = FALSE]), numeric(ncol(x))))
  centers <- .unit_norm(centers)
  between <- tcrossprod(centers)
  diag(between) <- -Inf
  showable <- !ids %in% as.character(hide)
  rows <- withr::with_seed(seed, lapply(seq_along(keys), function(j) {
    members <- which(held & g == keys[j])
    fit <- as.vector(x[members, , drop = FALSE] %*% centers[j, ])
    near <- which.max(between[j, ])
    rivals <- which(held & g == keys[near])
    rival_fit <- as.vector(x[rivals, , drop = FALSE] %*% centers[j, ])
    open <- showable[members]
    open_rivals <- rivals[showable[rivals]]
    open_rival_fit <- rival_fit[showable[rivals]]
    pool <- members[open]
    tibble::tibble(
      group = keys[j],
      n = length(members),
      coherence = mean(fit),
      nearest = keys[near],
      separation = between[j, near],
      random_units = list(ids[pool[sample.int(length(pool), min(n_random, length(pool)))]]),
      boundary_unit = list(ids[pool[which.min(fit[open])]]),
      neighbor_units = list(ids[open_rivals[order(open_rival_fit, decreasing = TRUE)][seq_len(min(n_neighbor, length(open_rivals)))]]))
  }))
  return(dplyr::arrange(dplyr::bind_rows(rows), dplyr::desc(.data$n)))
}

#' @title Apply Keep, Split, Merge, and Drop Verdicts to a Grouping
#'
#' @description
#' Rebuilds the grouping from one round of researcher verdicts. Drops apply
#' first and leave their units in no group. Merges come next, because a merge
#' changes what the remaining groups are compared against; each split then
#' re-partitions that group alone, choosing the number of parts with the
#' highest cosine silhouette among those whose every part meets `min_size`.
#'
#' @details
#' Merges apply before splits. Merge chains resolve to their last target, so
#' "g1" into "g2" and "g2" into "g3" in one round leave every unit of the three
#' groups in "g3". A split verdict on a group that also receives a merge in the
#' same round partitions the merged units, not the group as it stood before the
#' round. A split verdict on a group merged away in the same round has no
#' effect. Units with an `NA` group pass through unchanged.
#'
#' @param groups Group label per unit, as given to [group_evidence()].
#' @param ruling Data frame with `group`, `verdict` ("keep", "split", "merge",
#'   or "drop"), and `merge_with` (the target group, for merges).
#' @param embeddings Numeric matrix, one row per unit; needed for splits.
#' @param min_size Smallest part a split may create.
#' @param max_parts Most parts a split may create.
#' @param seed Seed for the split partition.
#'
#' @return A character vector of new group labels, one per unit. Split parts
#'   take the parent label plus a letter ("g1a", "g1b"). A group the rule cannot
#'   split into parts of at least `min_size` keeps its label, with a warning.
#'
#' @seealso [group_evidence()], [ruling_settled()].
#' @concept qualitative-coding
#' @export
apply_ruling <- function(groups, ruling, embeddings = NULL, min_size = 10,
                         max_parts = 4, seed = 2026) {
  .require_columns(ruling, c("group", "verdict"), "ruling")
  verdict <- tolower(trimws(as.character(ruling$verdict)))
  bad <- setdiff(verdict, c("keep", "split", "merge", "drop"))
  if (length(bad) > 0) stop("Unknown verdict(s): ", paste(bad, collapse = ", "), call. = FALSE)
  g <- as.character(groups)
  target <- if ("merge_with" %in% names(ruling)) as.character(ruling$merge_with) else rep(NA_character_, nrow(ruling))
  merges <- verdict == "merge"
  if (any(merges & (is.na(target) | !target %in% g))) {
    stop("Every merge needs a merge_with naming an existing group.", call. = FALSE)
  }
  dropped <- as.character(ruling$group[verdict == "drop"])
  if (any(merges & target %in% dropped)) {
    stop("A group cannot merge into a dropped group.", call. = FALSE)
  }
  g[g %in% dropped] <- NA_character_
  keys <- unique(stats::na.omit(c(g, as.character(ruling$group))))
  parent <- stats::setNames(keys, keys)
  find <- function(k) {
    while (parent[[k]] != k) k <- parent[[k]]
    return(k)
  }
  for (i in which(merges)) {
    from <- find(as.character(ruling$group[i]))
    to <- find(target[i])
    if (from != to) parent[[from]] <- to
  }
  g <- vapply(g, function(k) if (is.na(k)) NA_character_ else find(k), character(1), USE.NAMES = FALSE)
  splits <- intersect(as.character(ruling$group[verdict == "split"]), g)
  if (length(splits) > 0 && is.null(embeddings)) {
    stop("embeddings are required to split a group.", call. = FALSE)
  }
  x <- if (length(splits) > 0) .unit_norm(embeddings) else NULL
  for (k in splits) {
    members <- which(g == k)
    options <- .split_candidates(x[members, , drop = FALSE], min_size, max_parts, seed)
    if (length(options) == 0) {
      warning("Group ", k, " cannot be split into parts of at least ", min_size,
              " units; it keeps its label.", call. = FALSE)
      next
    }
    scores <- vapply(options, function(p) .cosine_silhouette(x[members, , drop = FALSE], p), numeric(1))
    best <- options[[which.max(scores)]]
    g[members] <- paste0(k, letters[best])
  }
  return(g)
}

#' @title Has the Refinement Settled?
#'
#' @description
#' The stopping rule for refinement rounds, stated before the rounds begin: the
#' loop ends on the first round in which every group is kept.
#'
#' @param rulings Verdict table with `round` and `verdict`, as stored in a
#'   coding project.
#'
#' @return `TRUE` when the latest round keeps every group, otherwise `FALSE`.
#'
#' @seealso [apply_ruling()].
#' @concept qualitative-coding
#' @export
ruling_settled <- function(rulings) {
  if (is.null(rulings) || nrow(rulings) == 0) return(FALSE)
  last <- rulings[rulings$round == max(rulings$round), , drop = FALSE]
  return(all(tolower(last$verdict) == "keep"))
}

#' @title Record Units Read During Refinement
#'
#' @description
#' Appends the units a researcher opened, so the report can state how much of
#' the corpus refinement read and the holdout can exclude every unit seen.
#'
#' @param units_read Existing table, or `NULL` to start one.
#' @param unit_ids Units opened.
#' @param round Refinement round.
#' @param step Where they were read, e.g. "ruling" or "annotate".
#' @param coder Coder name.
#'
#' @return The table with new rows appended; units already recorded for the
#'   same round, step, and coder are not repeated.
#'
#' @seealso [draw_holdout()].
#' @concept qualitative-coding
#' @export
log_units_read <- function(units_read = NULL, unit_ids, round, step, coder) {
  if (is.null(units_read)) units_read <- .read_columns()
  rows <- tibble::tibble(unit_id = as.character(unit_ids), round = as.integer(round),
                         step = as.character(step), coder = as.character(coder),
                         timestamp = Sys.time())
  out <- dplyr::bind_rows(units_read, rows)
  return(out[!duplicated(out[c("unit_id", "round", "step", "coder")]), ])
}

#' @title Draw a Blind Holdout From Units Never Read
#'
#' @description
#' Draws the confirmation sample only from units no one opened during
#' refinement, so confirmation tests the codebook on units it was not built
#' from.
#'
#' @param unit_ids All unit identifiers.
#' @param units_read Table from [log_units_read()], or a character vector of
#'   unit identifiers to exclude.
#' @param n Sample size.
#' @param strata Optional grouping, one value per `unit_ids` (e.g. survey
#'   question). Sizes follow each stratum's share of the available units,
#'   rounded by largest remainder. Missing values form their own stratum.
#' @param seed Seed for the draw.
#' @param clusters Optional grouping, one value per `unit_ids` (e.g.
#'   participant). Whole clusters are held out, so no unit in the holdout shares
#'   a cluster with a unit left in. Clusters are drawn until the holdout is as
#'   close to `n` units as whole clusters allow. A cluster with any unit read is
#'   not eligible. Cannot be combined with `strata`.
#'
#' @return A character vector of unit identifiers. When fewer than `n` units
#'   remain, all of them are returned with a warning.
#'
#' @seealso [log_units_read()], [code_agreement()].
#' @concept qualitative-coding
#' @export
draw_holdout <- function(unit_ids, units_read = NULL, n = 50, strata = NULL, seed = 2026,
                         clusters = NULL) {
  ids <- as.character(unit_ids)
  seen <- if (is.data.frame(units_read)) units_read$unit_id else as.character(units_read)
  open <- !ids %in% seen
  if (!is.null(clusters)) {
    if (!is.null(strata)) stop("Use strata or clusters, not both.", call. = FALSE)
    return(.draw_clusters(ids, open, clusters, n, seed))
  }
  if (sum(open) < n) {
    warning(sum(open), " units remain unread; the holdout takes all of them.", call. = FALSE)
    return(ids[open])
  }
  if (is.null(strata)) return(withr::with_seed(seed, sample(ids[open], n)))
  if (length(strata) != length(ids)) {
    stop("strata must have one value per unit_ids.", call. = FALSE)
  }
  s <- as.character(strata)[open]
  s[is.na(s)] <- "(missing)"
  pool <- split(ids[open], s)
  share <- lengths(pool) / sum(open) * n
  size <- floor(share)
  extra <- n - sum(size)
  if (extra > 0) {
    top <- order(share - size, decreasing = TRUE)[seq_len(extra)]
    size[top] <- size[top] + 1
  }
  picks <- withr::with_seed(seed, Map(function(p, k) p[sample.int(length(p), k)], pool, size))
  return(unname(unlist(picks)))
}

#' @title Replay Every Recorded Round
#'
#' @description
#' Rebuilds the current grouping from the detected grouping and every round of
#' verdicts, in round order. Units placed in a new group during a round move to
#' it after that round's verdicts apply.
#'
#' @param groups Detected group label per unit, named by unit identifier.
#'   `NA` marks units no group holds.
#' @param rulings Verdict table with `round`, `group`, `verdict`, and
#'   `merge_with`, as stored in a coding project. Rows with verdict "new" record
#'   new groups and are skipped here.
#' @param embeddings Numeric matrix, one row per unit; needed for splits.
#' @param new_units Optional table with `round`, `group`, and `unit_id`: the
#'   units placed in each new group.
#' @param min_size,max_parts,seed Passed to [apply_ruling()].
#'
#' @return A character vector of current group labels, named by unit
#'   identifier.
#'
#' @seealso [apply_ruling()], [check_ruling()].
#' @concept qualitative-coding
#' @export
replay_rulings <- function(groups, rulings, embeddings = NULL, new_units = NULL,
                           min_size = 10, max_parts = 4, seed = 2026) {
  ids <- names(groups)
  if (is.null(ids)) stop("groups must be named by unit identifier.", call. = FALSE)
  g <- as.character(groups)
  for (r in sort(unique(rulings$round))) {
    rows <- rulings[rulings$round == r & tolower(rulings$verdict) != "new", , drop = FALSE]
    g <- apply_ruling(g, rows, embeddings, min_size = min_size, max_parts = max_parts, seed = seed)
    added <- if (is.null(new_units)) NULL else new_units[new_units$round == r, , drop = FALSE]
    if (any(!added$unit_id %in% ids)) stop("new_units lists a unit not in groups.", call. = FALSE)
    g[match(added$unit_id, ids)] <- as.character(added$group)
  }
  return(stats::setNames(g, ids))
}

#' @keywords internal
.blank <- function(x) {
  return(is.na(x) | !nzchar(trimws(as.character(x))))
}

#' @keywords internal
.new_group_problems <- function(new, groups, hide) {
  if (is.null(new) || nrow(new) == 0) return(character(0))
  .require_columns(new, c("label", "definition", "unit_id"), "new")
  return(c(
    if (any(.blank(new$label) | .blank(new$definition))) "Every new group needs a label and a definition.",
    if (any(!new$unit_id %in% names(groups))) "A new group lists a unit that does not exist.",
    if (any(new$unit_id %in% as.character(hide))) "A new group lists a unit reserved for the holdout.",
    if (anyDuplicated(new$unit_id) > 0) "A unit is listed more than once in new groups."))
}

#' @title Check One Round of Verdicts
#'
#' @description
#' Lists what is missing or inconsistent in a round before it is recorded, in
#' plain sentences. An empty result means the round can be recorded.
#'
#' @param ruling Data frame with `group`, `verdict`, and optionally
#'   `merge_with` and `label`, one row per current group.
#' @param groups Current group label per unit, named by unit identifier, as
#'   returned by [replay_rulings()].
#' @param new Optional data frame of new groups with `label`, `definition`, and
#'   `unit_id`, one row per unit placed in a new group.
#' @param hide Unit identifiers reserved for the holdout.
#'
#' @return A character vector of problems; empty when the round is complete.
#'   A round that keeps every group and adds none settles the refinement, so it
#'   also needs a distinct, non-empty label for every group.
#'
#' @seealso [apply_ruling()], [ruling_settled()].
#' @concept qualitative-coding
#' @export
check_ruling <- function(ruling, groups, new = NULL, hide = NULL) {
  .require_columns(ruling, c("group", "verdict"), "ruling")
  verdict <- tolower(trimws(as.character(ruling$verdict)))
  column <- function(name) if (name %in% names(ruling)) as.character(ruling[[name]]) else rep(NA_character_, nrow(ruling))
  target <- column("merge_with")
  label <- column("label")
  merging <- verdict %in% "merge"
  settling <- all(verdict %in% "keep") && (is.null(new) || nrow(new) == 0)
  return(c(
    if (!setequal(ruling$group, stats::na.omit(groups))) "The ruling does not list the current groups.",
    if (any(!verdict %in% c("keep", "split", "merge", "drop"))) "Every group needs a verdict: keep, split, merge, or drop.",
    if (any(merging & (!target %in% ruling$group | target == ruling$group))) "Every merge needs another group to merge into.",
    if (any(merging & target %in% ruling$group[verdict %in% "drop"])) "A group cannot merge into a dropped group.",
    if (settling && (any(.blank(label)) || anyDuplicated(tolower(trimws(label))) > 0)) {
      "Every group needs its own label before the rounds can settle."
    },
    .new_group_problems(new, groups, hide)))
}

#' @keywords internal
.label_prompt <- function(context, known) {
  confirmed <- if (is.null(known) || nrow(known) == 0) "" else paste0(
    "Definitions already confirmed by the researcher. Match their register and stay distinct from them:\n",
    paste(sprintf("%s: %s", known$label, known$definition), collapse = "\n"), "\n\n")
  return(paste0(
    "These sentences come from one group found by clustering ", context %||% "texts", ". ",
    "The grouping is fixed: name what the sentences hold in common, and neither regroup nor ",
    "subdivide them. The last sentence is the group's furthest member, and the definition must ",
    "still cover it.\nName what the writer is doing, experiencing, or claiming, not the topic the ",
    "sentence mentions. Use a short phrase in ordinary words, starting with an -ing verb where ",
    "that reads naturally: 'weighing cost against benefit' rather than 'cost'. Use American ",
    "English spelling in both the label and definition.\n\n", confirmed,
    'Return only {"label": "<short phrase>", "definition": "<one sentence stating what a ',
    'sentence must express to belong here>"}.'))
}

#' @title Suggest a Label and Definition for Each Group
#'
#' @description
#' Asks an AI provider to name what each group's sentences hold in common, from
#' a random sample of its units plus its furthest member. Labels name what the
#' writer does rather than the topic. Suggestions are for the researcher to
#' accept or revise.
#'
#' @param evidence Output of [group_evidence()].
#' @param groups Current group label per unit, named by unit identifier.
#' @param texts Unit text, named by unit identifier.
#' @param hide Unit identifiers never sent, such as a drawn holdout.
#' @param known Optional data frame with `group`, `label`, and `definition`.
#'   Groups listed here keep their label without a call, and their definitions
#'   are shown so new labels stay distinct.
#' @param context Optional phrase describing the texts, e.g. "open-ended survey
#'   responses from teachers".
#' @param n_examples Units sampled per group, besides the furthest member.
#' @param provider AI provider: "auto" (default), "openai", "gemini", or "ollama" (local).
#' @param model Optional model id; provider default when NULL.
#' @param temperature Sampling temperature (default 0).
#' @param api_key Optional API key; falls back to the provider env var.
#' @param max_tokens Response token cap (default 200).
#' @param seed Seed for the unit sample; also sent to OpenAI as the request seed.
#'
#' @return A tibble with `group`, `label`, `definition`, and `source` ("ai",
#'   "known", or "none" when the call failed or no key is available).
#'
#' @seealso [group_evidence()], [check_ruling()].
#' @concept qualitative-coding
#' @export
suggest_group_labels <- function(evidence, groups, texts, hide = NULL, known = NULL,
                                 context = NULL, n_examples = 6,
                                 provider = c("auto", "openai", "gemini", "ollama"),
                                 model = NULL, temperature = 0, api_key = NULL,
                                 max_tokens = 200, seed = 2026) {
  provider <- match.arg(provider)
  ask <- setdiff(evidence$group, known$group)
  resolved <- if (length(ask) > 0) .resolve_provider(provider, api_key) else NULL
  prompt <- .label_prompt(context, known)
  rows <- lapply(evidence$group, function(k) {
    if (k %in% known$group) return(.known_label(known, k))
    if (is.null(resolved)) return(tibble::tibble(group = k, label = NA_character_,
                                                 definition = NA_character_, source = "none"))
    shown <- .label_units(evidence, groups, k, hide, n_examples, seed)
    .ask_label(k, texts[shown], prompt, resolved, model, temperature, max_tokens, seed)
  })
  return(dplyr::bind_rows(rows))
}

#' @keywords internal
.known_label <- function(known, k) {
  row <- known[known$group == k, , drop = FALSE][1, ]
  return(tibble::tibble(group = k, label = as.character(row$label),
                        definition = as.character(row$definition), source = "known"))
}

#' @keywords internal
.label_units <- function(evidence, groups, k, hide, n_examples, seed) {
  edge <- unlist(evidence$boundary_unit[evidence$group == k])
  ids <- setdiff(names(groups)[groups %in% k], c(as.character(hide), edge))
  return(c(withr::with_seed(seed, ids[sample.int(length(ids), min(n_examples, length(ids)))]), edge))
}

#' @keywords internal
.ask_label <- function(k, shown, prompt, resolved, model, temperature, max_tokens, seed) {
  parsed <- tryCatch(.extract_json(call_llm_api(
    provider = resolved$provider, system_prompt = prompt,
    user_prompt = paste(shown, collapse = "\n"), model = model, temperature = temperature,
    max_tokens = max_tokens, api_key = resolved$api_key, seed = seed)), error = function(e) NULL)
  label <- trimws(as.character(parsed$label %||% NA_character_)[1])
  definition <- trimws(as.character(parsed$definition %||% NA_character_)[1])
  return(tibble::tibble(group = k, label = label, definition = definition,
                        source = if (.blank(label)) "none" else "ai"))
}
