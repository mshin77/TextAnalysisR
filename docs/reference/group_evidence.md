# Evidence for Ruling on Each Group

Summarizes each group from an unsupervised grouping for a researcher to
rule on: how tightly its units sit around their center (coherence),
which other group sits closest and how close (separation), units drawn
at random inside the group, its furthest member, and the closest group's
units that fit this group best. Random draws rather than the most
central units are shown, because the center is a biased sample of a
group.

## Usage

``` r
group_evidence(
  embeddings,
  groups,
  unit_ids = NULL,
  n_random = 3,
  n_neighbor = 2,
  hide = NULL,
  seed = 2026
)
```

## Arguments

- embeddings:

  Numeric matrix, one row per unit.

- groups:

  Group label per unit. `NA`, `0`, and `"0"` mark units no group holds
  and are left out.

- unit_ids:

  Unit identifiers. Defaults to `rownames(embeddings)`, then row
  positions.

- n_random:

  Units drawn at random inside each group.

- n_neighbor:

  Units shown from the closest group.

- hide:

  Unit identifiers never shown as evidence, such as a drawn holdout.
  They still count toward coherence and separation.

- seed:

  Seed for the random draws.

## Value

A tibble with one row per group: `group`, `n`, `coherence`, `nearest`,
`separation`, and list columns `random_units`, `boundary_unit`, and
`neighbor_units` holding unit identifiers. Separation above coherence
raises the question of a merge; the units answer it.

## See also

[`apply_ruling()`](https://mshin77.github.io/TextAnalysisR/reference/apply_ruling.md)
to act on the verdicts.
