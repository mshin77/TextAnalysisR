# Calculate Topic Words by Period

Finds the top words of each topic in each time period with the
class-based TF-IDF used by BERTopic. Each topic-period pair is one
class: word share in the class times log(1 + average words per class /
word count across all classes). Topics stay fixed, so the words show how
the content of a topic shifts over time.

## Usage

``` r
calculate_topic_words_by_period(
  texts,
  topics,
  periods,
  n_words = 5,
  outlier_topics = c(-1, 0),
  stop_words = quanteda::stopwords("en"),
  min_docs = 1
)
```

## Arguments

- texts:

  Character vector of documents.

- topics:

  Topic of each document.

- periods:

  Period of each document (for example a year or a factor of year
  ranges). Factor levels set the period order.

- n_words:

  Number of top words per topic and period (default: 5).

- outlier_topics:

  Topic ids to leave out (default: -1 and 0).

- stop_words:

  Words to remove (default: quanteda English stop words).

- min_docs:

  Keep only words that appear in at least this many documents (default:
  1).

## Value

A tibble with columns topic, period, documents and words.
