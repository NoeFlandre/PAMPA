# 0005. Texts the splitter left whole become sentences, or leave the release

Status: Accepted (2026-12-09)

## Context

Release v3.0 split text only in the 85 languages of SaT and kept the rest whole in `unlabelled`: 1,328,162 rows. 92% of
them are Wikipedia and Wikivoyage paragraphs, many of them bot templates and reference lists, and nearly all their
places have sentences from another language edition. The OSM descriptions and the website pages reach about 96,000
places that have no sentence. SaT needs no language: it splits Chechen or Tatar about as well as those it was trained on.

## Decision

- Each OSM description is one sentence. Each readable website page is split with SaT (`sat-3l-sm`, pinned). Both are
  labelled in the repair's rounds and join `data/`.
- Wikipedia and Wikivoyage paragraphs leave the release.
- A new row's language is GlotLID's when it is at least 0.9 sure and `data/` already has that language, else its
  page's, else `und_Zzzz`.
- The edit link (`[ edit ]`) that starts some sentences is stripped, and their new text is labelled and translated again.
- `unlabelled` is deleted in the same release as the label repair ([ADR 0004](0004-repair-failed-labels.md)).

## Consequences

- About 92,000 more polygons have sentences.
- `data/` gains sentences in languages that the relevance benchmark does not cover, so their labels are not validated.
- The corpus no longer holds unsplit Wikipedia text in Egyptian Arabic, Chechen, Tatar and others.
