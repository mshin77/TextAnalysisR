# Call Ollama Chat API

Makes a chat request to a local Ollama server, so text stays on the
machine.

## Usage

``` r
call_ollama_chat(
  system_prompt,
  user_prompt,
  model = "llama3.2",
  temperature = 0,
  max_tokens = 150,
  host = Sys.getenv("OLLAMA_HOST", "http://localhost:11434")
)
```

## Arguments

- system_prompt:

  Character string with system instructions

- user_prompt:

  Character string with user message

- model:

  Ollama model name, pulled beforehand with `ollama pull` (default:
  "llama3.2")

- temperature:

  Numeric temperature for response randomness (default: 0)

- max_tokens:

  Maximum number of tokens to generate (default: 150)

- host:

  Ollama server address (default: OLLAMA_HOST or
  "http://localhost:11434")

## Value

Character string with the model's response
