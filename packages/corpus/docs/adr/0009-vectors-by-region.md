# 0009. The vectors are sorted by the region of their text

Status: Accepted (2027-01-02), not in a release yet

## Context

Most readers of the vectors want one country or one region. Up to v5.4 the vectors were in no order, and no column said
where a text comes from. The vectors of one region were in 1,376 of the 1,477 row groups of `embeddings/` (the median of
386 regions), so a reader downloaded about 40 of its 44 GB.

## Decision

- `embeddings/` and `embeddings_en/` have a `region` column and are sorted by it (`vector_files`).
- A text written in more than one region is stored once, under `several`. These texts come first.
- `embed-fill` writes each folder whole, in one commit. The same vectors always give the same files.

## Considered

- A vector for each region of a text: nothing to explain, but a text would no longer have exactly one vector.
- Leaving `region` empty for the texts of more than one region: a filter on a region would lose them without a word.
- Sorting without putting these texts first: they are spread over the regions, and the median region is in 113 row groups.
- A file per region: 387 files of very different sizes, and the shared texts still need one of their own.

## Consequences

- With the sentences of v5.5, one region takes 17 of the 1,769 row groups of `embeddings/` (median), about 0.5 GB. England,
  the largest, takes 93, about 2.8 GB. In `embeddings_en/` the median is 17 of 1,371.
- A reader of one region filters on the region and on `several`, 278,405 of the 35,365,932 texts.
- Every version that changes the sentences uploads both folders again, about 96 GB, where it used to send only the new
  vectors.
