test_that("search_embedding_topics needs at least two seeds", {
  expect_error(search_embedding_topics(c("a text", "another text"), diag(2), seeds = 1), "at least two")
})
