# Remove Database Metadata Lines

Drops the header and trailer that database exports wrap around each
document, keeping the title and body. The header runs from the source
name to the `Body` marker; the trailer starts at `Classification`,
`End of Document`, or the first indexing field such as `Subject:` or
`Load-Date:`. Scattered copyright, length, byline, and dateline lines
are dropped wherever they appear.

Removal runs only when the text carries a news-export marker: a line
that is exactly `Body`, or starts with `Load-Date:` or
`End of Document`. Without one, a field-like line such as a table's
`Notes:` leaves the text intact.

## Usage

``` r
remove_metadata_lines(df, text_col = "text")
```

## Arguments

- df:

  Data frame of ingested lines, one row per paragraph.

- text_col:

  Name of the text column.

## Value

`df` with metadata rows removed, with a message giving the number of
lines dropped. `df` is returned unchanged when no export marker is
found, so text from other sources passes through.
