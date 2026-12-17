test_that("topic words by period returns one row per topic and period", {
  texts <- c("reading fluency adults", "reading speed adults", "teacher training literacy",
             "teacher beliefs literacy", "reading neural adults", "teacher knowledge literacy")
  topics <- c(1, 1, 2, 2, 1, 2)
  periods <- factor(c("early", "early", "early", "late", "late", "late"), levels = c("early", "late"))
  words <- calculate_topic_words_by_period(texts, topics, periods, n_words = 2)
  expect_equal(nrow(words), 4)
  expect_equal(levels(words$period), c("early", "late"))
  expect_equal(sum(words$documents), 6)
  expect_true(all(nchar(words$words) > 0))
})

test_that("topics are linked across periods by centroid similarity", {
  temporal_results <- list(
    early = list(embeddings = rbind(c(1, 0), c(0.9, 0.1), c(0, 1)),
                 topic_assignments = c(1, 1, 2),
                 topic_keywords = list(`1` = c("reading", "speed"), `2` = c("teacher", "beliefs"))),
    late = list(embeddings = rbind(c(1, 0.05), c(0.1, 1), c(0.05, 0.95), c(0, 0)),
                topic_assignments = c(1, 2, 2, 0),
                topic_keywords = list(`1` = c("reading", "neural"), `2` = c("teacher", "knowledge")))
  )
  topic_links <- link_period_topics(temporal_results, min_similarity = 0.8)
  expect_equal(nrow(topic_links$nodes), 4)
  expect_equal(nrow(topic_links$links), 2)
  expect_equal(topic_links$links$from_topic, topic_links$links$to_topic)
  expect_true(all(topic_links$links$similarity >= 0.8))
})

test_that("topic trends compare shares of linked topics", {
  temporal_results <- list(
    early = list(embeddings = rbind(c(1, 0), c(0.9, 0.1), c(0, 1), c(0.1, 0.9)),
                 topic_assignments = c(1, 1, 2, 2),
                 topic_keywords = list(`1` = c("reading", "speed"), `2` = c("teacher", "beliefs"))),
    late = list(embeddings = rbind(c(0.1, 1), c(1, 0.05), c(0.95, 0.1), c(0.9, 0)),
                topic_assignments = c(1, 2, 2, 2),
                topic_keywords = list(`1` = c("teacher", "knowledge"), `2` = c("reading", "neural")))
  )
  topic_trends <- identify_topic_trends(temporal_results)
  reading_link <- topic_trends[topic_trends$from_topic == "1", ]
  expect_equal(reading_link$to_topic, "2")
  expect_equal(reading_link$share_change, 0.25)
})

test_that("trend curves shade only periods of change", {
  shares <- expand.grid(topic = c("A", "B"), year = 2014:2018)
  shares$fitted <- 0.2
  shares$low <- 0.1
  shares$high <- 0.3
  shares$share <- 0.2
  change_periods <- data.frame(topic = c("A", "B"), start = c(2014, 2015), end = c(2016, 2018),
                               direction = c("Increasing", "Stable"))
  trend_plot <- plot_topic_trend_curves(shares, change_periods)
  expect_s3_class(trend_plot, "ggplot")
  expect_equal(nrow(trend_plot$layers[[1]]$data), 1)
})

test_that("topic evolution places each topic in its period column", {
  temporal_results <- list(
    `2020` = list(embeddings = rbind(c(0.1, 1), c(0, 1)),
                  topic_assignments = c(1, 1),
                  topic_keywords = list(`1` = c("teacher", "knowledge"))),
    `2019` = list(embeddings = rbind(c(1, 0), c(0.9, 0.1), c(0, 1)),
                  topic_assignments = c(1, 1, 2),
                  topic_keywords = list(`1` = c("reading", "speed"), `2` = c("teacher", "beliefs")))
  )
  topic_links <- link_period_topics(temporal_results, min_similarity = 0.8)
  expect_equal(unique(topic_links$nodes$period), c("2019", "2020"))
  skip_if_not_installed("plotly")
  evolution_plot <- plotly::plotly_build(plot_topic_evolution(topic_links))
  sankey_nodes <- evolution_plot$x$data[[1]]$node
  expect_equal(as.vector(sankey_nodes$x), c(0.001, 0.001, 0.999))
  expect_equal(as.vector(sankey_nodes$y), c(0.25, 0.75, 0.5))
})
