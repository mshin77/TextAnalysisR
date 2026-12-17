# Process PDF File (Unified Entry Point)

Unified PDF processing:

1.  Multimodal (R-native pdftools + Vision LLM) if enabled

2.  R pdftools text extraction as fallback

Pages with 500 or fewer characters of extracted text (up to 50) are
rendered and uploaded to the vision provider (OpenAI or Google). Check
that the provider is allowed for data under IRB or consent limits.
Descriptions are marked `[AI-generated page description]` to keep them
apart from source text.

## Usage

``` r
process_pdf_unified(
  file_path,
  use_multimodal = FALSE,
  vision_provider = "gemini",
  vision_model = NULL,
  api_key = NULL,
  describe_images = TRUE
)
```

## Arguments

- file_path:

  Character string path to PDF file

- use_multimodal:

  Logical, enable multimodal extraction

- vision_provider:

  Character, "openai" or "gemini"

- vision_model:

  Character, model name

- api_key:

  Character, API key (if using openai/gemini)

- describe_images:

  Logical, generate image descriptions

## Value

List: success, data, type, method, message

## See also

[`import_files()`](https://mshin77.github.io/TextAnalysisR/reference/import_files.md)
for the generic file-loading entry point;
[`describe_image()`](https://mshin77.github.io/TextAnalysisR/reference/describe_image.md)
for standalone image captioning
