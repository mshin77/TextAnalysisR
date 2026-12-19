# Describe Image with OpenAI Vision API

Describe Image with OpenAI Vision API

## Usage

``` r
describe_image_openai(
  image_base64,
  prompt =
    "Describe this image: charts, diagrams, tables, and text. Extract visible text.",
  model = "gpt-6-luna",
  max_tokens = 500,
  api_key,
  mime_type = "image/png",
  timeout = 120
)
```

## Arguments

- image_base64:

  Character string of base64-encoded PNG image

- prompt:

  Character string describing what to extract

- model:

  Character string, OpenAI model name (default: "gpt-6-luna")

- max_tokens:

  Integer, maximum tokens in response (default: 500)

- api_key:

  Character string, OpenAI API key

- mime_type:

  Image media type (default: "image/png")

- timeout:

  Request timeout in seconds (default: 120)

## Value

Character string description, or NULL on failure
