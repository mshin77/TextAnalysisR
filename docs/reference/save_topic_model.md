# Save a Fitted Topic Model

Saves the BERTopic model of a
[`fit_embedding_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_embedding_model.md)
result to a directory, with the R-side results in `fit.rds`.

## Usage

``` r
save_topic_model(fit, path, overwrite = FALSE)
```

## Arguments

- fit:

  Result of
  [`fit_embedding_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_embedding_model.md)
  with `method = "umap_hdbscan"`.

- path:

  Destination directory.

- overwrite:

  Replace an existing saved model at `path`. Default: FALSE.

## Value

`fit`, invisibly.

## Details

The model is pickled together with its embedding model, so the saved
folder is tied to the installed bertopic, sentence-transformers, and
torch versions. Load only folders from trusted sources: unpickling can
run arbitrary code.

## See also

[`load_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/load_topic_model.md),
[`transform_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/transform_topic_model.md).
