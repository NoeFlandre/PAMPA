# 0006. A sentence that either model calls relevant has a vector

Status: Accepted (2026-12-30)

## Context

Two models label each sentence, and the release gives both labels as equals. Up to v5.4 a sentence had a vector when
LFM2.5 said yes, or when LFM2.5 gave no usable answer and Gemma said yes. The 9,005,312 sentences that only Gemma calls
relevant had none, about a quarter of its relevant sentences.

## Decision

- A sentence has a vector, and its translation too, when LFM2.5 or Gemma said yes (`embedding.needed`).
- The PCA maps and the Corpus Explorer keep reading the sentences that LFM2.5 labelled relevant.

## Considered

- Leaving the rule: a reader of the Gemma labels has to compute the missing vectors first.
- A vector for every sentence: about 120 GB more, against 18 GB, mostly for text that no model links to land.

## Consequences

- The rule keeps every vector of v5.4 and adds 6,821,761 to `embeddings/` and 4,979,137 to `embeddings_en/`
  ([#745](https://github.com/NoeFlandre/PAMPA/issues/745)).
- `crosscheck --embeddings` finds these texts without a vector in v5.4 and older.
