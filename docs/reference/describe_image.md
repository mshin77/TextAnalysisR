# Describe Image Using Vision LLM

Unified dispatcher for image description using vision LLMs. Routes to
the appropriate provider (OpenAI or Gemini).

## Usage

``` r
describe_image(
  image_base64,
  provider = "gemini",
  model = NULL,
  api_key = NULL,
  prompt =
    "Describe this image: charts, diagrams, tables, and text. Extract visible text.",
  timeout = 120,
  mime_type = "image/png"
)
```

## Arguments

- image_base64:

  Character string of base64-encoded PNG image

- provider:

  Character: "openai" or "gemini"

- model:

  Character: Model name (uses provider default if NULL)

- api_key:

  Character: API key; falls back to OPENAI_API_KEY or GEMINI_API_KEY

- prompt:

  Character: Description prompt

- timeout:

  Numeric: Request timeout in seconds (default: 120)

- mime_type:

  Character: Image media type, such as "image/png" or "image/jpeg"

## Value

Character string description, or NULL on failure
