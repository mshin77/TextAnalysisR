# Detect a File's Text Encoding

Reads the byte-order mark, and falls back to a UTF-8 validity check, to
pick the encoding a file should be read with. Excel and several survey
platforms export UTF-16, which fails to read as UTF-8.

## Usage

``` r
sniff_encoding(path)
```

## Arguments

- path:

  Path to a text file.

## Value

One of "UTF-8", "UTF-16LE", "UTF-16BE", or "windows-1252".

## See also

[`to_utf8()`](https://mshin77.github.io/TextAnalysisR/reference/to_utf8.md)
to repair strings already in memory.
