# Apply Keep, Split, Merge, and Drop Verdicts to a Grouping

Rebuilds the grouping from one round of researcher verdicts. Drops apply
first and leave their units in no group. Merges come next, because a
merge changes what the remaining groups are compared against; each split
then re-partitions that group alone, choosing the number of parts with
the highest cosine silhouette among those whose every part meets
`min_size`.

## Usage

``` r
apply_ruling(
  groups,
  ruling,
  embeddings = NULL,
  min_size = 10,
  max_parts = 4,
  seed = 2026
)
```

## Arguments

- groups:

  Group label per unit, as given to
  [`group_evidence()`](https://mshin77.github.io/TextAnalysisR/reference/group_evidence.md).

- ruling:

  Data frame with `group`, `verdict` ("keep", "split", "merge", or
  "drop"), and `merge_with` (the target group, for merges).

- embeddings:

  Numeric matrix, one row per unit; needed for splits.

- min_size:

  Smallest part a split may create.

- max_parts:

  Most parts a split may create.

- seed:

  Seed for the split partition.

## Value

A character vector of new group labels, one per unit. Split parts take
the parent label plus a letter ("g1a", "g1b"). A group the rule cannot
split into parts of at least `min_size` keeps its label, with a warning.

## Details

Merges apply before splits. Merge chains resolve to their last target,
so "g1" into "g2" and "g2" into "g3" in one round leave every unit of
the three groups in "g3". A split verdict on a group that also receives
a merge in the same round partitions the merged units, not the group as
it stood before the round. A split verdict on a group merged away in the
same round has no effect. Units with an `NA` group pass through
unchanged.

## See also

[`group_evidence()`](https://mshin77.github.io/TextAnalysisR/reference/group_evidence.md),
[`ruling_settled()`](https://mshin77.github.io/TextAnalysisR/reference/ruling_settled.md).
