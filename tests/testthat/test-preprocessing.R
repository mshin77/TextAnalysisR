test_that("prep_texts works with default settings", {
  df <- data.frame(united_texts = c(
    "Solve 2 + 3 = 5 for the value of x.",
    "Find the area of a circle with radius 4 cm."
  ))
  toks <- prep_texts(df, text_field = "united_texts")
  expect_s3_class(toks, "tokens")
  expect_equal(length(toks), 2)
})

test_that("math_mode = TRUE preserves numbers", {
  df <- data.frame(united_texts = c("Compute 3 + 4 = 7 quickly."))
  toks_default <- prep_texts(df, text_field = "united_texts")
  toks_math    <- prep_texts(df, text_field = "united_texts", math_mode = TRUE)

  flat_default <- as.character(unlist(as.list(toks_default)))
  flat_math    <- as.character(unlist(as.list(toks_math)))

  expect_false(any(c("3", "4", "7") %in% flat_default))
  expect_true(all(c("3", "4", "7") %in% flat_math))
})

test_that("math_mode = TRUE preserves math operators", {
  df <- data.frame(united_texts = c("Solve x + y = 10 and x - y = 2."))
  toks <- prep_texts(df, text_field = "united_texts", math_mode = TRUE)
  flat <- as.character(unlist(as.list(toks)))
  expect_true("+" %in% flat)
  expect_true("=" %in% flat)
  expect_true("-" %in% flat)
})

test_that("math_mode = TRUE strips sentence-end punctuation", {
  df <- data.frame(united_texts = c("Solve 2 + 3, then check the answer."))
  toks <- prep_texts(df, text_field = "united_texts", math_mode = TRUE)
  flat <- as.character(unlist(as.list(toks)))
  expect_false("." %in% flat)
  expect_false("," %in% flat)
})

test_that("math_mode overrides remove_* flags even when set TRUE", {
  df <- data.frame(united_texts = c("3 + 4 = 7"))
  toks <- prep_texts(df, text_field = "united_texts",
                     math_mode = TRUE,
                     remove_punct   = TRUE,
                     remove_symbols = TRUE,
                     remove_numbers = TRUE)
  flat <- as.character(unlist(as.list(toks)))
  expect_true("3" %in% flat)
  expect_true("+" %in% flat)
})

test_that(".clean_text drops markup but keeps comparison operators", {
  cleaned <- TextAnalysisR:::.clean_text(
    c("<p>Hello</p><br/>World", "<ul><li>one</li></ul>", "if a < b and c > d"))
  expect_equal(trimws(cleaned), c("Hello World", "one", "if a < b and c > d"))
})

test_that("mask_personal_info masks contact details and labelled names and counts them", {
  masked <- mask_personal_info(c(
    "Email jo@school.org or call 309-555-1234; ID 123-45-6789.",
    "A student named Maria Lopez likes fractions."))
  expect_equal(as.vector(masked), c(
    "Email [EMAIL] or call [PHONE]; ID [ID].",
    "A student named [NAME] likes fractions."))
  expect_equal(attr(masked, "masked"), c(email = 1L, id = 1L, phone = 1L, name = 1L))
})

test_that("mask_personal_info leaves ordinary text and missing values alone", {
  masked <- mask_personal_info(c("Compare 3/4 and 2/3, then 125 x 12.", NA))
  expect_equal(as.vector(masked), c("Compare 3/4 and 2/3, then 125 x 12.", NA))
  expect_equal(sum(attr(masked, "masked")), 0L)
})

test_that(".clean_text removes only real HTML tags and keeps tag-like text", {
  expect_equal(TextAnalysisR:::.clean_text("a<b and c>d"), "a<b and c>d")
  expect_equal(TextAnalysisR:::.clean_text("<custom>keep</custom>"), "<custom>keep</custom>")
  expect_equal(trimws(TextAnalysisR:::.clean_text('<span class="x">Hi</span> <img src="a.png"/>')), "Hi")
})

test_that(".clean_text decodes entities and repairs replacement characters", {
  damaged <- paste0("Korea", intToUtf8(0xef), intToUtf8(0xbf), intToUtf8(0xbd), "s policy")
  expect_equal(TextAnalysisR:::.clean_text("a &lt; b &amp; c"), "a < b & c")
  expect_equal(TextAnalysisR:::.clean_text(damaged), "Korea's policy")
})

test_that("prep_texts drops punctuation and symbols by default", {
  toks <- prep_texts(data.frame(united_texts = "Scores rose. Fluency improved & held."),
                     text_field = "united_texts")
  feats <- quanteda::featnames(quanteda::dfm(toks))
  expect_false("." %in% feats)
  expect_false("&" %in% feats)
  expect_true("fluency" %in% feats)
})

test_that("two-column PDF pages read left column then right column", {
  left <- sprintf("left column line %d with several words", 1:6)
  right <- sprintf("right column line %d with words", 1:8)
  page <- paste(c(sprintf("%-46s%s", left, right[1:6]), sprintf("%46s%s", "", right[7:8])), collapse = "\n")
  expect_equal(TextAnalysisR:::.pdf_page_lines(page)$text, c(left, right))
})

test_that("line-end hyphens join only when the joined word occurs elsewhere", {
  out <- TextAnalysisR:::.pdf_page_lines("an evidence-\nbased plan and evidence based work\nan inter-\nvention and an intervention")$text
  expect_true(any(grepl("evidence-based", out, fixed = TRUE)))
  expect_true(any(grepl("an intervention and", out, fixed = TRUE)))
})

test_that("pasted text keeps blank-line paragraph breaks", {
  d <- import_files("Copy and Paste Text", text_input = "One. Two.\n\nThree.\r\n\r\nFour.")
  expect_equal(d$text, "One. Two.\n\nThree.\n\nFour.")
  expect_equal(nrow(split_texts(c(a = d$text), "paragraph")), 3L)
})

test_that("unite_cols keeps blank-line paragraph breaks and flattens single newlines", {
  df <- data.frame(text = "One  line\nstill one.\n\n\nSecond para.", stringsAsFactors = FALSE)
  out <- unite_cols(df, c("text"))
  expect_equal(out$united_texts, "One line still one.\n\nSecond para.")
  expect_equal(nrow(split_texts(c(a = out$united_texts), "paragraph")), 2L)
})

test_that(".fix_broken_chars restores apostrophes and drops stray markers", {
  x <- c("don\ufffdt stop", "caf\u00ef\u00bf\u00bd ", "clean")
  expect_equal(TextAnalysisR:::.fix_broken_chars(x), c("don't stop", "caf ", "clean"))
})

test_that(".fix_broken_chars handles fraction-expanded markers", {
  expect_equal(TextAnalysisR:::.fix_broken_chars("SAMG\u00ef\u00bf1\u20442\u00ef\u00bf1\u20442s office"), "SAMG's office")
})

test_that(".fix_broken_chars keeps apostrophes after non-ASCII letters", {
  expect_equal(TextAnalysisR:::.fix_broken_chars("caf\u00e9\ufffds"), "caf\u00e9's")
})
