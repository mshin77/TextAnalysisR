# Import Image Files as Text

Converts image files into text documents by sending each image to a
vision model and keeping the returned description and transcribed text
as the document body. One row per image.

## Usage

``` r
import_images(
  file_paths,
  provider = "gemini",
  model = NULL,
  api_key = NULL,
  prompt = NULL,
  labels = NULL
)
```

## Arguments

- file_paths:

  Character vector of image file paths.

- provider:

  Character: "openai" or "gemini".

- model:

  Character: vision model name; the provider default is used when NULL.

- api_key:

  Character: API key for the chosen provider.

- prompt:

  Character: instruction passed to the vision model. `NULL` (default)
  asks for a transcription of visible text followed by a description of
  any chart, diagram, table, or figure.

- labels:

  Character vector of document labels, defaulting to the file names.

## Value

A tibble with `text` and `category` columns. Images the model could not
describe are dropped.

## See also

[`describe_image()`](https://mshin77.github.io/TextAnalysisR/reference/describe_image.md)
for the single-image call;
[`import_files()`](https://mshin77.github.io/TextAnalysisR/reference/import_files.md)
for text formats
