topic_texts <- c(u1 = "Text to speech helps reading", u2 = "Speech tools read text aloud",
                 u3 = "Training takes time", u4 = "Time and training cost money",
                 u5 = "Students learn with tools", u6 = "Learn more with student tools", u7 = "zz unassigned")
topic_ids <- c("g1", "g1", "g2", "g2", "g10", "g10", NA)
topic_vectors <- diag(7) + 0.1

test_that("score_topic_words follows the c-TF-IDF formula and drops stop words", {
  scores <- score_topic_words(topic_texts, topic_ids)
  expect_setequal(rownames(scores), c("g1", "g2", "g10"))
  expect_false(any(c("to", "and", "with", "more") %in% colnames(scores)))
  expect_true("zz" %in% colnames(scores))
  words <- strsplit(tolower(topic_texts), " ")
  words <- lapply(words, setdiff, quanteda::stopwords("en"))
  sizes <- c(sum(lengths(words[1:2])), sum(lengths(words[3:4])), sum(lengths(words[5:6])), 2)
  expect_equal(unname(scores["g1", "speech"]), 2 / sizes[1] * log(1 + mean(sizes) / 2))
  expect_true(all(c("and", "with") %in% colnames(score_topic_words(topic_texts, topic_ids, stop_words = character(0)))))
})

test_that("contractions on the Snowball list are removed whole", {
  scores <- score_topic_words(c("I don't use tools", "They don\u2019t buy apps"), c("g1", "g2"))
  expect_setequal(colnames(scores), c("use", "tools", "buy", "apps"))
})

test_that("the built-in English list follows scikit-learn", {
  skip_on_cran()
  skip_if_not_installed("reticulate")
  skip_if_not(reticulate::py_module_available("sklearn"))
  scores <- score_topic_words(topic_texts, topic_ids, stop_words = "english")
  expect_setequal(rownames(scores), c("g1", "g2", "g10"))
  expect_false(any(c("more", "with") %in% colnames(scores)))
  expect_equal(unname(scores["g2", "training"]), 2 / 7 * log(1 + mean(c(9, 7, 6, 2)) / 2))
})

test_that("a theme labeled none stays in the scores", {
  scores <- score_topic_words(topic_texts, replace(topic_ids, topic_ids %in% "g1", "none"))
  expect_setequal(rownames(scores), c("none", "g2", "g10"))
})

test_that("merged topics are scored as one topic", {
  merged <- replace(topic_ids, topic_ids == "g10", "g1")
  scores <- score_topic_words(topic_texts, merged)
  expect_setequal(rownames(scores), c("g1", "g2"))
  expect_gt(scores["g1", "learn"], 0)
  expect_equal(names(top_topic_words(scores, n = 2)), rownames(scores))
  expect_equal(unname(lengths(top_topic_words(scores, n = 2))), c(2, 2))
})

test_that("plot_topic_hierarchy draws one leaf per topic and escapes labels", {
  skip_if_not_installed("plotly")
  scores <- score_topic_words(topic_texts, topic_ids)
  tree <- plotly::plotly_build(plot_topic_hierarchy(scores, labels = c(g1 = "a <b>", g2 = "b", g10 = "c"),
                                                    sizes = c(g1 = 2, g2 = 2, g10 = 2), level = "themes"))
  expect_setequal(tree$x$layout$yaxis$ticktext, c("a &lt;b&gt;", "b", "c"))
  expect_length(tree$x$data[[2]]$x, 5)
  expect_match(tree$x$data[[2]]$text[1], "2 sentences")
  sized <- plotly::plotly_build(plot_topic_hierarchy(scores, sizes = c(g1 = 2, g2 = 3, g10 = 4)))
  expect_true(any(startsWith(sized$x$layout$yaxis$ticktext, "g10: ")))
  expect_error(plot_topic_hierarchy(scores["g1", , drop = FALSE]), "at least two")
})

test_that("topics are compared by meaning when embeddings are given", {
  skip_if_not_installed("plotly")
  vectors <- rbind(c(1, 0), c(1, 0), c(0, 1), c(0, 1), c(1, 0.2), c(1, 0.2), c(5, 5))
  scores <- score_topic_words(topic_texts, topic_ids)
  tree <- plotly::plotly_build(plot_topic_hierarchy(scores, vectors = vectors, topics = topic_ids))
  tips <- tree$x$data[[2]]$text
  first_join <- tips[grepl("Group 1", tips, fixed = TRUE)][1]
  expect_match(first_join, sprintf("Similarity in meaning %.2f (average)", 1 / sqrt(1.04)), fixed = TRUE)
  expect_match(first_join, sprintf("Ward distance %.2f", 1 - 1 / sqrt(1.04)), fixed = TRUE)
  expect_match(first_join, "1 topic joins 1 topic</b>.*Group 1</span><br>g1(0)?: .*Group 2</span><br>g1(0)?: ")
  expect_false(grepl("g2:", first_join, fixed = TRUE))
  expect_match(tree$x$layout$title$text, "Similarity in Meaning")
  by_words <- plotly::plotly_build(plot_topic_hierarchy(scores))
  expect_match(by_words$x$layout$title$text, "Word Similarity")
  expect_true(any(grepl("Closest topic in words", by_words$x$data[[2]]$text, fixed = TRUE)))
})

test_that("write_sentence_workbook follows each sentence to its final label", {
  skip_if_not_installed("openxlsx")
  skip_if_not_installed("readxl")
  file <- withr::local_tempfile(fileext = ".xlsx")
  write_sentence_workbook(topic_texts, topic_ids, topic_vectors, file,
                          merged = c(g1 = "g1", g2 = "g2", g10 = "g1"), labels = c(g1 = "Tools"),
                          llm_labels = c(g1 = "using tools", g2 = "reading", g10 = "naming tools"),
                          sources = paste0("doc", 1:7))
  expect_equal(readxl::excel_sheets(file), c("Topics", "Sentences"))
  topics <- readxl::read_excel(file, "Topics")
  sentences <- readxl::read_excel(file, "Sentences")
  expect_equal(topics$Topic, c("g1", "g2", "g10"))
  expect_equal(topics$`Final label`, c("Tools", NA, "Tools"))
  expect_equal(topics$`LLM label`, c("using tools", "reading", "naming tools"))
  expect_equal(nrow(sentences), 6)
  expect_equal(sentences$`Final label`[sentences$Topic == "g10"], c("Tools", "Tools"))
  expect_false("u7" %in% sentences$`Sentence ID`)
  expect_equal(sentences$Words, lengths(strsplit(sentences$Sentence, " ")))
  write_sentence_workbook(topic_texts, topic_ids, topic_vectors, file, unit = "Text")
  expect_true(all(is.na(readxl::read_excel(file, "Topics")$`Merged topic`)))
})

test_that("projects saved before merging existed open with an empty topics column", {
  path <- withr::local_tempfile(fileext = ".rds")
  old <- unclass(new_coding_project("A"))
  old$topic_labels <- tibble::tibble(topic = "g1", sentences = 3L, top_words = "a", llm_label = "x",
                                     llm_definition = "y", custom_label = "", coder2_check = "", coder2_note = "")
  saveRDS(old, path)
  expect_identical(read_coding_project(path)$topic_labels$topics, NA_character_)
})

test_that("STM words, shares and merged topics replace the c-TF-IDF defaults", {
  skip_if_not_installed("plotly")
  skip_if_not_installed("openxlsx")
  scores <- score_topic_words(topic_texts, topic_ids)
  words <- c(g1 = "aa, bb, cc, dd", g2 = "ee, ff, gg, hh", g10 = "ii, jj, kk, ll")
  tree <- plotly::plotly_build(plot_topic_hierarchy(scores, top_words = words))
  expect_setequal(tree$x$layout$yaxis$ticktext, c("g1: aa, bb, cc", "g2: ee, ff, gg", "g10: ii, jj, kk"))
  shares <- c(0.4, 0.9, 0.5, 0.6, 0.7, 0.3, NA)
  examples <- topic_label_table(topic_texts, topic_ids, topic_vectors, shares = shares)
  expect_equal(examples$sentence_1[match("g1", examples$topic)], topic_texts[["u2"]])
  expect_equal(examples$similarity_1[match("g1", examples$topic)], 0.9)
  file <- withr::local_tempfile(fileext = ".xlsx")
  write_sentence_workbook(topic_texts, topic_ids, topic_vectors, file, labels = c(g1 = "one", g2 = "two"),
                          word_scores = scores, top_words = words, shares = shares,
                          merged_topics = c("g1", "g1", "g2", "g1", "g2", "g2", NA))
  sentences <- openxlsx::read.xlsx(file, sheet = 2, sep.names = " ")
  expect_equal(sentences$`Merged topic`[sentences$`Sentence ID` == "u4"], "g1")
  expect_equal(sentences$`Final label`[sentences$`Sentence ID` == "u4"], "one")
  expect_equal(sentences$`Topic share`[sentences$`Sentence ID` == "u2"], 0.9)
})
