# 0003. Every platform is capped at 1,000 photos per H3 cell, by a seeded hash

Status: Accepted (2026-12-08), amended 2026-12-10 to cap every platform (GeoReSeT-Corpus#235)

## Context

Mapillary and Wikimedia photos crowd into a few cities and roads. Left as they are, they would dominate any
model trained on the dataset, and storage and captioning costs would go to near-duplicate street views.

## Decision

- In each H3 cell at resolution 5 (about 250 km²), each platform keeps at most 1,000 photos (`cap.py`). The cap
  was first written for Mapillary and Wikimedia only; it now holds for every platform, so a new source cannot
  crowd a cell unchecked. On the v3.0 data this dropped nothing: no other platform had a cell above 1,000.
- The iNaturalist subset is already the best 1,000 photos per cell by contrast, chosen upstream, so the cap keeps
  all of it and never overrides that ranking.
- Within a cell, the photos kept are those whose SHA-256 of a fixed seed, the platform and the photo id sorts
  first. The choice does not depend on row order and is the same on every run.
- `cap` only reports the photos to drop; `rewrite-cap` removes them from the shards, the index and the flags.
  Nothing records the dropped photos.

## Consequences

- The dataset is more even across places, and the same source table always gives the same photos. That table
  is private, so the choice cannot be made again from public data.
- Dense places are under-represented compared with the platforms.
- Changing the cap or the seed means a new rewrite of the shards, not an edit in place.
