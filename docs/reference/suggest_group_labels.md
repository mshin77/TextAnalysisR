# Suggest a Label and Definition for Each Group

Asks an AI provider to name what each group's sentences hold in common,
from a random sample of its units plus its furthest member. Labels name
what the writer does rather than the topic. Suggestions are for the
researcher to accept or revise.

## Usage

``` r
suggest_group_labels(
  evidence,
  groups,
  texts,
  hide = NULL,
  known = NULL,
  context = NULL,
  n_examples = 6,
  provider = c("auto", "openai", "gemini", "ollama"),
  model = NULL,
  temperature = 0,
  api_key = NULL,
  max_tokens = 200,
  seed = 2026
)
```

## Arguments

- evidence:

  Output of
  [`group_evidence()`](https://mshin77.github.io/TextAnalysisR/reference/group_evidence.md).

- groups:

  Current group label per unit, named by unit identifier.

- texts:

  Unit text, named by unit identifier.

- hide:

  Unit identifiers never sent, such as a drawn holdout.

- known:

  Optional data frame with `group`, `label`, and `definition`. Groups
  listed here keep their label without a call, and their definitions are
  shown so new labels stay distinct.

- context:

  Optional phrase describing the texts, e.g. "open-ended survey
  responses from teachers".

- n_examples:

  Units sampled per group, besides the furthest member.

- provider:

  AI provider: "auto" (default), "openai", "gemini", or "ollama"
  (local).

- model:

  Optional model id; provider default when NULL.

- temperature:

  Sampling temperature (default 0).

- api_key:

  Optional API key; falls back to the provider env var.

- max_tokens:

  Response token cap (default 200).

- seed:

  Seed for the unit sample; also sent to OpenAI as the request seed.

## Value

A tibble with `group`, `label`, `definition`, and `source` ("ai",
"known", or "none" when the call failed or no key is available).

## See also

[`group_evidence()`](https://mshin77.github.io/TextAnalysisR/reference/group_evidence.md),
[`check_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/check_ruling.md).
