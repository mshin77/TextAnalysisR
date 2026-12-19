# Export a Coding Project for Other Coding Software

Writes the whole coding project as a `.qdpx` file for other qualitative
coding software. The file holds every document, the codebook with its
themes as groups of codes, each confirmed coding as a coded passage, and
the memos as notes linked to their code or unit. Human codes keep their
passage; confirmed AI codes cover their whole unit. IDs come from names
and positions, so the same project always gets the same IDs.

## Usage

``` r
export_project(
  project,
  texts,
  file,
  unit = c("sentence", "paragraph", "document"),
  name = "TextAnalysisR project"
)
```

## Arguments

- project:

  Project from
  [`new_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/new_coding_project.md)
  or
  [`read_coding_project()`](https://mshin77.github.io/TextAnalysisR/reference/read_coding_project.md).

- texts:

  Named character vector of documents; names are the `doc_id` values the
  project's units were cut from.

- file:

  Path of the `.qdpx` file to write.

- unit:

  Unit the project was coded in: "sentence", "paragraph", or "document",
  as given to
  [`split_texts()`](https://mshin77.github.io/TextAnalysisR/reference/split_texts.md).

- name:

  Project name shown in the importing software.

## Value

The path, invisibly.
