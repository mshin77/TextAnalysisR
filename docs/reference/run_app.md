# Launch the TextAnalysisR app

Launch the TextAnalysisR Shiny application.

## Usage

``` r
run_app(launch.browser = interactive())
```

## Arguments

- launch.browser:

  Logical. Whether to open the app in a browser. Defaults to
  [`interactive()`](https://rdrr.io/r/base/interactive.html), which is
  FALSE in non-interactive sessions (e.g., Docker containers, servers).

## Value

No return value, called for side effects (launching Shiny app).

## Details

The Qualitative Coding tab autosaves its project file
(`coding-project-<coder>.rds`) to
`tools::R_user_dir("TextAnalysisR", "data")`. Set
`options(TextAnalysisR.project_dir = "<path>")` before launching to keep
the file next to an analysis project instead. The hosted app does not
autosave to disk; there the project is kept on the device and downloaded
with "Save project".

API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`) in a `.env` file in the
working directory are read for the app session only; variables already
set in the R session take precedence.

## Examples

``` r
if (interactive()) {
  run_app()
}
```
