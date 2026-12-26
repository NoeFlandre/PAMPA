# 0001. All Hub access goes through `pampa_photos.hub`

Status: Replaced on 2026-12-26 by [`pampa_common.hub`, the one door to the Hub](https://noeflandre.github.io/PAMPA/common/adr/0001-one-door-to-the-hub/)

## Context

The dataset holds hundreds of Parquet shards of images, written by many caption workers at once. The Hub
allows 12,000 resolver requests per 5 minutes for the whole account and 128 commits per hour per repository.
Workers that read file by file or commit file by file hit HTTP 429 and stall every job of the account.

## Decision

- Only `src/pampa_photos/hub.py` imports `hf_hub_download`, `snapshot_download` and `HfFileSystem`. Ruff's
  `banned-api` rule (`TID251`) and an import contract fail any other import of `huggingface_hub` (the explorer's
  Space upload is the named exception).
- Reads are paced, ask only for the columns they need and retry on 429, server errors and dropped connections.
- Every write goes through `commit`; `CommitBuffer` groups many files into one commit. The caption workers
  commit at most once every 10 minutes.

## Consequences

- Rate limits and retry policy change in one place, and tests replace one module.
- A new kind of Hub call needs a function in `hub.py` first.
