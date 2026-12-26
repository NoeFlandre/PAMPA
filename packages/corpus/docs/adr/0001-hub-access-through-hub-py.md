# 0001. All Hub access goes through `pampa_corpus.hub`

Status: Replaced on 2026-12-26 by [`pampa_common.hub`, the one door to the Hub](https://noeflandre.github.io/PAMPA/common/adr/0001-one-door-to-the-hub/)

## Context

The Hub allows 12,000 resolver requests per 5 minutes for the whole account, shared by every job of the three
PAMPA packages. A loop that reads one file at a time, or an `hf://` glob, uses that budget in minutes:
an `hf://` scan caused a storm of HTTP 429 answers once. A read without a pinned revision can also mix two
releases in one run.

## Decision

- Only `src/pampa_corpus/hub.py` imports `hf_hub_download`, `snapshot_download` and `HfFileSystem`. Ruff's
  `banned-api` rule (`TID251`) fails any other import.
- Reads pin a revision for the whole run, download each file once into a node-local cache and are paced to
  2.5 downloads a second. Many files are fetched with one `snapshot`, never file by file.
- Writes are batched into few large commits and retry on 429 with back-off.
- Import contracts keep the card and the figures free of Hub calls: they are rendered from local files.

## Consequences

- A rate limit or a retry policy changes in one place.
- Tests replace one module, not the client library.
- A new kind of Hub call needs a function in `hub.py` first, which is the point.
