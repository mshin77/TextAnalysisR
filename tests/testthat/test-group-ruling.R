.ruling_fixture <- function() {
  set.seed(1)
  centers <- rbind(c(1, 0, 0), c(0, 1, 0), c(0, 0, 1), c(1, 1, 0))
  emb <- do.call(rbind, lapply(1:4, function(k) {
    sweep(matrix(rnorm(30 * 3, sd = 0.05), ncol = 3), 2, centers[k, ], "+")
  }))
  rownames(emb) <- sprintf("u%03d", seq_len(nrow(emb)))
  groups <- c(rep("g1", 30), rep("g2", 30), rep("g3", 30), rep("g1", 30))
  list(emb = emb, groups = groups)
}

test_that("group_evidence returns one row per group with the evidence columns", {
  f <- .ruling_fixture()
  ev <- group_evidence(f$emb, f$groups, n_random = 3, n_neighbor = 2)
  expect_equal(nrow(ev), 3)
  expect_equal(ev$group[1], "g1")
  expect_equal(ev$n, c(60L, 30L, 30L))
  expect_true(all(lengths(ev$random_units) == 3))
  expect_true(all(lengths(ev$neighbor_units) == 2))
  expect_true(all(unlist(ev$random_units[ev$group == "g2"]) %in% rownames(f$emb)[61:90 - 30]))
})

test_that("group_evidence draws the same units for the same seed", {
  f <- .ruling_fixture()
  a <- group_evidence(f$emb, f$groups, seed = 7)
  b <- group_evidence(f$emb, f$groups, seed = 7)
  expect_identical(a$random_units, b$random_units)
})

test_that("group_evidence leaves out units no group holds", {
  f <- .ruling_fixture()
  g <- f$groups
  g[1:5] <- "0"
  g[6:8] <- NA
  ev <- group_evidence(f$emb, g)
  expect_equal(ev$n[ev$group == "g1"], 52L)
  expect_false(any(c("u001", "u006") %in% unlist(ev$random_units)))
})

test_that("apply_ruling merges into the target and resolves mutual merges to one group", {
  f <- .ruling_fixture()
  one_way <- apply_ruling(f$groups, tibble::tibble(group = "g3", verdict = "merge", merge_with = "g2"))
  expect_setequal(unique(one_way), c("g1", "g2"))
  mutual <- apply_ruling(f$groups, tibble::tibble(group = c("g2", "g3"), verdict = "merge",
                                                  merge_with = c("g3", "g2")))
  expect_equal(length(unique(mutual)), 2)
  expect_true(all(mutual[31:90] == mutual[31]))
})

test_that("apply_ruling splits a group that holds two clusters", {
  f <- .ruling_fixture()
  out <- apply_ruling(f$groups, tibble::tibble(group = "g1", verdict = "split"), f$emb, min_size = 10)
  expect_setequal(unique(out[f$groups == "g1"]), c("g1a", "g1b"))
  expect_equal(length(unique(out[1:30])), 1)
  expect_false(out[1] == out[91])
  expect_equal(out[31:90], f$groups[31:90])
})

test_that("apply_ruling keeps a group it cannot split into large enough parts", {
  f <- .ruling_fixture()
  expect_warning(out <- apply_ruling(f$groups, tibble::tibble(group = "g2", verdict = "split"),
                                     f$emb, min_size = 20), "cannot be split")
  expect_equal(out, f$groups)
})

test_that("apply_ruling rejects unknown verdicts and merges without a target", {
  f <- .ruling_fixture()
  expect_error(apply_ruling(f$groups, tibble::tibble(group = "g1", verdict = "maybe")), "Unknown verdict")
  expect_error(apply_ruling(f$groups, tibble::tibble(group = "g1", verdict = "merge", merge_with = NA)),
               "merge_with")
  expect_error(apply_ruling(f$groups, tibble::tibble(group = "g1", verdict = "split")), "embeddings")
})

test_that("ruling_settled is TRUE only when the latest round keeps every group", {
  r <- tibble::tibble(round = c(1L, 1L, 2L, 2L), verdict = c("split", "keep", "keep", "keep"))
  expect_true(ruling_settled(r))
  expect_false(ruling_settled(r[1:2, ]))
  expect_false(ruling_settled(NULL))
})

test_that("log_units_read appends without repeating the same read", {
  r <- log_units_read(NULL, c("u1", "u2"), round = 1, step = "ruling", coder = "A")
  r <- log_units_read(r, c("u2", "u3"), round = 1, step = "ruling", coder = "A")
  expect_equal(r$unit_id, c("u1", "u2", "u3"))
  r <- log_units_read(r, "u1", round = 2, step = "ruling", coder = "A")
  expect_equal(nrow(r), 4)
})

test_that("draw_holdout never returns a unit that was read", {
  ids <- sprintf("u%03d", 1:200)
  read <- log_units_read(NULL, ids[1:60], round = 1, step = "ruling", coder = "A")
  h <- draw_holdout(ids, read, n = 50, seed = 3)
  expect_length(h, 50)
  expect_false(any(h %in% ids[1:60]))
  expect_identical(h, draw_holdout(ids, read$unit_id, n = 50, seed = 3))
})

test_that("draw_holdout allocates strata by their share of unread units", {
  ids <- sprintf("u%03d", 1:100)
  strata <- rep(c("Q7", "Q8", "Q9"), times = c(50, 30, 20))
  h <- draw_holdout(ids, NULL, n = 10, strata = strata, seed = 1)
  expect_length(h, 10)
  expect_equal(as.vector(table(strata[match(h, ids)])), c(5, 3, 2))
})

test_that("draw_holdout returns every unread unit with a warning when too few remain", {
  ids <- sprintf("u%02d", 1:10)
  expect_warning(h <- draw_holdout(ids, ids[1:7], n = 5), "remain unread")
  expect_setequal(h, ids[8:10])
})

test_that("apply_ruling keeps a group too small or too uniform to split", {
  f <- .ruling_fixture()
  g <- f$groups
  g[1] <- "g9"
  expect_warning(out <- apply_ruling(g, tibble::tibble(group = "g9", verdict = "split"), f$emb), "cannot be split")
  expect_equal(out[1], "g9")
  flat <- f$emb
  flat[61:90, ] <- matrix(c(0, 0, 1), nrow = 30, ncol = 3, byrow = TRUE)
  expect_warning(out <- apply_ruling(f$groups, tibble::tibble(group = "g3", verdict = "split"), flat), "cannot be split")
  expect_true(all(out[61:90] == "g3"))
})

test_that("apply_ruling splits a part again in a later round", {
  f <- .ruling_fixture()
  once <- apply_ruling(f$groups, tibble::tibble(group = "g1", verdict = "split"), f$emb, min_size = 10)
  part <- once[1]
  twice <- suppressWarnings(apply_ruling(once, tibble::tibble(group = part, verdict = "split"), f$emb, min_size = 10))
  expect_true(all(startsWith(twice[once == part], part)))
  expect_equal(twice[once != part], once[once != part])
})

test_that("group_evidence never shows hidden units", {
  f <- .ruling_fixture()
  hidden <- rownames(f$emb)[c(1:20, 31:50, 61:80, 91:110)]
  ev <- group_evidence(f$emb, f$groups, hide = hidden)
  shown <- unlist(c(ev$random_units, ev$boundary_unit, ev$neighbor_units))
  expect_false(any(shown %in% hidden))
  expect_equal(ev$n, c(60L, 30L, 30L))
})

test_that("draw_holdout checks strata length and keeps missing strata as their own stratum", {
  ids <- sprintf("u%02d", 1:20)
  read <- log_units_read(NULL, character(0), round = 1L, step = "ruling", coder = "A")
  expect_error(draw_holdout(ids, read, n = 4, strata = rep("a", 5)), "one value per")
  s <- c(rep("a", 10), rep(NA, 10))
  picked <- draw_holdout(ids, read, n = 4, strata = s)
  expect_length(picked, 4)
  expect_equal(sum(picked %in% ids[11:20]), 2)
})

test_that("apply_ruling resolves a merge chain before splitting the merged group", {
  f <- .ruling_fixture()
  ruling <- tibble::tibble(group = c("g1", "g2", "g3"), verdict = c("merge", "merge", "split"),
                           merge_with = c("g2", "g3", NA))
  out <- apply_ruling(f$groups, ruling, f$emb, min_size = 10)
  expect_true(all(startsWith(out, "g3")))
  expect_false(any(out %in% c("g1", "g2", "g3")))
  expect_gte(length(unique(out)), 2)
  expect_equal(length(unique(out[61:90])), 1)
  expect_false(out[1] == out[61])
})

test_that("apply_ruling passes NA groups through merges and splits", {
  f <- .ruling_fixture()
  g <- f$groups
  g[c(1, 31, 61)] <- NA
  ruling <- tibble::tibble(group = c("g3", "g1"), verdict = c("merge", "split"), merge_with = c("g2", NA))
  out <- apply_ruling(g, ruling, f$emb, min_size = 10)
  expect_true(all(is.na(out[c(1, 31, 61)])))
  expect_false(anyNA(out[-c(1, 31, 61)]))
  expect_true(all(out[62:90] == "g2"))
  expect_true(all(startsWith(out[c(2:30, 91:120)], "g1")))
})

test_that("apply_ruling leaves the units of a dropped group in no group", {
  f <- .ruling_fixture()
  out <- apply_ruling(f$groups, tibble::tibble(group = "g3", verdict = "drop"))
  expect_true(all(is.na(out[61:90])))
  expect_equal(out[-(61:90)], f$groups[-(61:90)])
})

test_that("apply_ruling refuses a merge into a dropped group", {
  f <- .ruling_fixture()
  ruling <- tibble::tibble(group = c("g2", "g3"), verdict = c("merge", "drop"), merge_with = c("g3", NA))
  expect_error(apply_ruling(f$groups, ruling), "dropped")
})

test_that("draw_holdout with clusters holds out whole clusters only", {
  ids <- sprintf("u%03d", 1:100)
  person <- rep(sprintf("p%02d", 1:25), each = 4)
  h <- draw_holdout(ids, NULL, n = 20, clusters = person, seed = 1)
  expect_length(h, 20)
  held <- unique(person[ids %in% h])
  expect_true(all(ids[person %in% held] %in% h))
  expect_identical(h, draw_holdout(ids, NULL, n = 20, clusters = person, seed = 1))
})

test_that("draw_holdout with clusters skips a cluster with any unit read", {
  ids <- sprintf("u%03d", 1:100)
  person <- rep(sprintf("p%02d", 1:25), each = 4)
  h <- draw_holdout(ids, ids[c(1, 5)], n = 40, clusters = person, seed = 2)
  expect_false(any(person[ids %in% h] %in% c("p01", "p02")))
})

test_that("draw_holdout with clusters lands as close to n as whole clusters allow", {
  ids <- sprintf("u%03d", 1:30)
  person <- rep(c("a", "b", "c"), times = c(5, 10, 15))
  h <- draw_holdout(ids, NULL, n = 9, clusters = person, seed = 4)
  expect_true(length(h) %in% c(5, 10, 15, 20, 25, 30))
  expect_lte(abs(length(h) - 9), 6)
})

test_that("draw_holdout refuses strata with clusters and missing clusters", {
  ids <- sprintf("u%02d", 1:10)
  expect_error(draw_holdout(ids, n = 4, strata = rep("a", 10), clusters = rep("p", 10)), "not both")
  expect_error(draw_holdout(ids, n = 4, clusters = c(rep("p", 9), NA)), "non-missing")
})

test_that("replay_rulings applies each round in order and places new-group units", {
  f <- .ruling_fixture()
  detected <- stats::setNames(f$groups, rownames(f$emb))
  rulings <- tibble::tibble(round = c(1L, 1L, 1L, 1L, 2L, 2L, 2L),
                            group = c("g1", "g2", "g3", "n1_1", "g1", "g2", "n1_1"),
                            verdict = c("keep", "keep", "drop", "new", "keep", "merge", "keep"),
                            merge_with = c(NA, NA, NA, NA, NA, "g1", NA))
  new_units <- tibble::tibble(round = 1L, group = "n1_1", unit_id = c("u061", "u062"))
  out <- replay_rulings(detected, rulings, f$emb, new_units)
  expect_equal(names(out), rownames(f$emb))
  expect_equal(unname(out[c("u061", "u062")]), c("n1_1", "n1_1"))
  expect_true(all(is.na(out[63:90])))
  expect_true(all(out[31:60] == "g1"))
})

test_that("replay_rulings returns the detected groups when nothing is recorded", {
  groups <- c(u1 = "g1", u2 = NA, u3 = "g2")
  empty <- tibble::tibble(round = integer(0), group = character(0), verdict = character(0))
  expect_equal(replay_rulings(groups, empty), groups)
  expect_error(replay_rulings(unname(groups), empty), "named")
})

test_that("check_ruling returns nothing for a complete round", {
  groups <- c(u1 = "g1", u2 = "g2", u3 = "g3", u4 = NA)
  ruling <- tibble::tibble(group = c("g1", "g2", "g3"), verdict = c("keep", "merge", "split"),
                           merge_with = c(NA, "g1", NA), label = c("a", "b", "c"))
  expect_length(check_ruling(ruling, groups), 0)
})

test_that("check_ruling names a missing verdict, a bad merge, and a merge into a drop", {
  groups <- c(u1 = "g1", u2 = "g2", u3 = "g3")
  ruling <- tibble::tibble(group = c("g1", "g2", "g3"), verdict = c("", "merge", "drop"),
                           merge_with = c(NA, "g3", NA))
  problems <- check_ruling(ruling, groups)
  expect_true(any(grepl("needs a verdict", problems)))
  expect_true(any(grepl("dropped group", problems)))
  ruling$merge_with[2] <- "g2"
  expect_true(any(grepl("another group", check_ruling(ruling, groups))))
  expect_true(any(grepl("current groups", check_ruling(ruling[1:2, ], groups))))
})

test_that("check_ruling asks for distinct labels only when the round would settle", {
  groups <- c(u1 = "g1", u2 = "g2")
  ruling <- tibble::tibble(group = c("g1", "g2"), verdict = "keep", label = c("same", "Same"))
  expect_true(any(grepl("own label", check_ruling(ruling, groups))))
  ruling$verdict[2] <- "split"
  expect_length(check_ruling(ruling, groups), 0)
})

test_that("check_ruling checks new groups for labels, units, and the holdout", {
  groups <- c(u1 = "g1", u2 = NA, u3 = NA)
  ruling <- tibble::tibble(group = "g1", verdict = "keep", label = "a")
  new <- tibble::tibble(label = c("b", ""), definition = c("def", "def"), unit_id = c("u2", "u9"))
  problems <- check_ruling(ruling, groups, new = new, hide = "u3")
  expect_true(any(grepl("label and a definition", problems)))
  expect_true(any(grepl("does not exist", problems)))
  held <- tibble::tibble(label = "b", definition = "def", unit_id = c("u2", "u3", "u2"))
  problems <- check_ruling(ruling, groups, new = held, hide = "u3")
  expect_true(any(grepl("holdout", problems)))
  expect_true(any(grepl("more than once", problems)))
})

test_that("suggest_group_labels asks once per new group and never sends hidden units", {
  f <- .ruling_fixture()
  groups <- stats::setNames(f$groups, rownames(f$emb))
  texts <- stats::setNames(paste("text", rownames(f$emb)), rownames(f$emb))
  hidden <- rownames(f$emb)[c(1:10, 31:40)]
  ev <- group_evidence(f$emb, groups, hide = hidden)
  sent <- character(0)
  fake <- function(provider, system_prompt, user_prompt, ...) {
    sent <<- c(sent, user_prompt)
    '{"label": "weighing options", "definition": "A sentence weighs options."}'
  }
  testthat::local_mocked_bindings(call_llm_api = fake, .package = "TextAnalysisR")
  known <- tibble::tibble(group = "g3", label = "kept label", definition = "kept definition")
  out <- suggest_group_labels(ev, groups, texts, hide = hidden, known = known,
                              provider = "openai", api_key = "test")
  expect_equal(out$group, ev$group)
  expect_equal(out$source[out$group == "g3"], "known")
  expect_equal(out$label[out$group == "g1"], "weighing options")
  expect_length(sent, 2)
  expect_false(any(vapply(paste("text", hidden), function(h) any(grepl(h, sent, fixed = TRUE)), logical(1))))
})

test_that("suggest_group_labels returns blank labels when no provider key is available", {
  f <- .ruling_fixture()
  groups <- stats::setNames(f$groups, rownames(f$emb))
  texts <- stats::setNames(rownames(f$emb), rownames(f$emb))
  ev <- group_evidence(f$emb, groups)
  withr::with_envvar(c(OPENAI_API_KEY = "", GEMINI_API_KEY = ""), {
    out <- suppressMessages(suggest_group_labels(ev, groups, texts, provider = "openai"))
  })
  expect_true(all(out$source == "none"))
  expect_true(all(is.na(out$label)))
})
