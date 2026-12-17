# Topic Coherence in Embedding Space

Mean pairwise cosine similarity of documents within each topic. This is
a document-embedding measure, not word-based coherence (UMass, NPMI,
C_v). Every label in `topic_assignments` is scored, including any
outlier label.

## Usage

``` r
calculate_coherence(embeddings, topic_assignments)
```

## Arguments

- embeddings:

  Document embedding matrix (rows are documents).

- topic_assignments:

  Topic assignment per document.

## Value

A list with `coherence_scores`, `mean_coherence`, and `topic_coherence`
(named by topic).
