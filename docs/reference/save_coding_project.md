# Save a Qualitative Coding Project

Writes the project to an `.rds` file. The file is written beside the
target and renamed into place, so an interrupted save leaves the
previous file intact.

## Usage

``` r
save_coding_project(project, path, backup = TRUE)
```

## Arguments

- project:

  Project from
  [`new_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/new_coding_project.md)
  or
  [`read_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/read_coding_project.md).

- path:

  Destination `.rds` path.

- backup:

  Logical; copy the file being replaced to `<path>.bak` first. An app
  that saves repeatedly sets this only on its first save, so the backup
  keeps the state from before the session.

## Value

The saved project, invisibly, with its `saved` time updated.

## See also

[`read_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/read_coding_project.md).
