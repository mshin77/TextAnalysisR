# Repair Text to UTF-8

Re-encodes strings that are not valid UTF-8 and marks the result, so
text from a file read at the system codepage cannot reach the tokenizer
as undecodable bytes.

## Usage

``` r
to_utf8(x)
```

## Arguments

- x:

  Character vector.

## Value

A character vector, every element valid UTF-8. Bytes that cannot be
decoded become the currency sign, which is visible rather than silent.

## See also

[`sniff_encoding()`](https://mshin77.github.io/TextAnalysisR/reference/sniff_encoding.md)
to pick the encoding before reading.
