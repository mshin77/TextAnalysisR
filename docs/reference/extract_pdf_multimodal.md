# Extract PDF with Multimodal Analysis

Extract both text and visual content from PDFs using R-native pdftools
and vision LLM APIs. No Python required.

Pages with 500 or fewer characters of extracted text (up to 50) are
rendered and uploaded to the vision provider (OpenAI or Google). Check
that the provider is allowed for data under IRB or consent limits.
Descriptions are marked `[AI-generated page description]` to keep them
apart from source text.

## Usage

``` r
extract_pdf_multimodal(
  file_path,
  vision_provider = "gemini",
  vision_model = NULL,
  api_key = NULL,
  describe_images = TRUE,
  envname = "textanalysisr-env"
)
```

## Arguments

- file_path:

  Character string path to PDF file

- vision_provider:

  Character: "openai" or "gemini" (default)

- vision_model:

  Character: Model name

  - For OpenAI: "gpt-4.1", "gpt-4.1-mini"

  - For Gemini: "gemini-3.8-flash", "gemini-3.5-flash-lite"

- api_key:

  Character: API key (required for openai/gemini providers)

- describe_images:

  Logical: Convert page images to text descriptions (default: TRUE)

- envname:

  Character: Kept for backward compatibility, ignored

## Value

List with:

- success: Logical

- combined_text: Character string with all content for text analysis

- text_content: List of text chunks

- image_descriptions: List of image descriptions

- num_images: Integer count of described pages

- vision_provider: Character indicating provider used

- message: Character status message

## Details

**Workflow:**

1.  Extracts text using pdftools (R-native)

2.  Renders each page as an image

3.  Sends sparse-text pages to vision LLM for description

4.  Merges text + descriptions into a single text corpus
