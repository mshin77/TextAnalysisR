# Describe Image with Gemini Vision API

Describe Image with Gemini Vision API

## Usage

``` r
describe_image_gemini(
  image_base64,
  prompt =
    "Describe this image: charts, diagrams, tables, and text. Extract visible text.",
  model = "gemini-3.8-flash",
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

  Character string, Gemini model name (default: "gemini-3.8-flash")

- max_tokens:

  Integer, maximum tokens in response (default: 500)

- api_key:

  Character string, Gemini API key

- mime_type:

  Image media type (default: "image/png")

- timeout:

  Request timeout in seconds (default: 120)

## Value

Character string description, or NULL on failure
