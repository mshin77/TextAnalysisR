# Load a Fitted Topic Model

Reads a directory written by
[`save_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/save_topic_model.md).

## Usage

``` r
load_topic_model(path)
```

## Arguments

- path:

  Directory written by
  [`save_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/save_topic_model.md).

## Value

The
[`fit_embedding_model()`](https://mshin77.github.io/TextAnalysisR/reference/fit_embedding_model.md)
result with `bertopic_model` restored.

## Details

Load only folders from trusted sources: the BERTopic model is unpickled,
which can run arbitrary code.

## See also

[`save_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/save_topic_model.md),
[`transform_topic_model()`](https://mshin77.github.io/TextAnalysisR/reference/transform_topic_model.md).
