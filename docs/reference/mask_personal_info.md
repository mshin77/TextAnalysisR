# Mask Names and Contact Details

Replaces email addresses, phone numbers, ID numbers, and names written
after "named" or "name is" with placeholders. Optional; the original
text is not changed elsewhere, so keep the unmasked column if it is
needed. Automatic masking misses names written on their own, so check
the text as well.

## Usage

``` r
mask_personal_info(x)
```

## Arguments

- x:

  A character vector.

## Value

The masked character vector, with an attribute `"masked"`: a named
integer vector counting the replacements of each kind.

## See also

[`unite_cols()`](https://mshin77.github.io/TextAnalysisR/reference/unite_cols.md)

## Examples

``` r
masked <- mask_personal_info(c("Email jo@school.org", "A student named Maria Lopez"))
masked
#> [1] "Email [EMAIL]"          "A student named [NAME]"
#> attr(,"masked")
#> email    id phone  name 
#>     1     0     0     1 
attr(masked, "masked")
#> email    id phone  name 
#>     1     0     0     1 
```
