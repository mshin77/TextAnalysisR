test_that("unite_cols separates selected columns with two blank lines", {
  df <- data.frame(
    title = c("Hello", "Foo"),
    body  = c("World", "Bar"),
    other = c("x", "y"),
    stringsAsFactors = FALSE
  )
  out <- unite_cols(df, listed_vars = c("title", "body"))
  expect_true("united_texts" %in% names(out))
  expect_equal(out$united_texts, c("Hello\n\n\nWorld", "Foo\n\n\nBar"))
})

test_that("unite_cols replaces NA cells with empty string", {
  df <- data.frame(
    title = c("Alpha", NA, "Gamma"),
    body  = c(NA, "Beta", "Delta"),
    stringsAsFactors = FALSE
  )
  out <- unite_cols(df, listed_vars = c("title", "body"))
  expect_equal(out$united_texts, c("Alpha", "Beta", "Gamma\n\n\nDelta"))
  expect_false(any(grepl("\\bNA\\b", out$united_texts)))
})

test_that("unite_cols collapses internal whitespace from NA gaps", {
  df <- data.frame(
    a = c("one", NA),
    b = c(NA, "two"),
    c = c("three", "four"),
    stringsAsFactors = FALSE
  )
  out <- unite_cols(df, listed_vars = c("a", "b", "c"))
  expect_equal(out$united_texts, c("one\n\n\nthree", "two\n\n\nfour"))
})

test_that("unite_cols preserves docvar columns alongside united_texts", {
  df <- data.frame(
    title = c("A", "B"),
    body  = c("a", "b"),
    year  = c(2020L, 2021L),
    group = c("x", "y"),
    stringsAsFactors = FALSE
  )
  out <- unite_cols(df, listed_vars = c("title", "body"))
  expect_true(all(c("year", "group") %in% names(out)))
  expect_equal(out$year, c(2020L, 2021L))
})

test_that("answers without end punctuation stay separate sentences", {
  answers <- data.frame(q1 = c("Too expensive", NA), q2 = c("Hard to learn. Takes time", "No funding"))
  united <- unite_cols(answers, listed_vars = c("q1", "q2"))
  units <- split_texts(stats::setNames(united$united_texts, c("a", "b")), "sentence")
  expect_equal(units$unit_text, c("Too expensive", "Hard to learn.", "Takes time", "No funding"))
  expect_equal(units$doc_id, c("a", "a", "a", "b"))
})

test_that("a blank line inside an answer does not end its sentence", {
  united <- unite_cols(data.frame(q1 = "It costs\n\ntoo much", q2 = "No time"), listed_vars = c("q1", "q2"))
  expect_equal(united$united_texts, "It costs\n\ntoo much\n\n\nNo time")
  expect_equal(nrow(split_texts(united$united_texts, "sentence")), 2L)
  expect_equal(nrow(split_texts(united$united_texts, "paragraph")), 3L)
})
