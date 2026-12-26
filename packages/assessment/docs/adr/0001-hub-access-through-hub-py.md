# 0001. All Hub downloads go through `pampa_assessment.hub`

Status: Replaced on 2026-12-26 by [`pampa_common.hub`, the one door to the Hub](https://noeflandre.github.io/PAMPA/common/adr/0001-one-door-to-the-hub/)

## Context

The Hub allows 12,000 resolver requests per 5 minutes for the whole account, shared by every job of the three
PAMPA packages. Hundreds of GPU workers start at once on Grid'5000: if each one reads files one by one,
the account is rate limited (HTTP 429) and every job stalls.

## Decision

- Only `src/pampa_assessment/hub.py` imports `hf_hub_download`, `snapshot_download` and
  `HfFileSystem`. Ruff's `banned-api` rule (`TID251`) fails any other import.
- `hub.py` backs off on 429 (and on server errors for downloads from other servers). Many files come in one
  `snapshot`, never in a loop of single downloads.
- Source datasets are pinned to a revision in `settings.py`.
- Import contracts keep scoring, cards and figures free of Hub calls: they are computed from local files.

## Consequences

- The retry policy changes in one place, and tests replace one module.
- The back-off is `pampa_common.retry`, the policy shared by every PAMPA package.

<!-- allowed names: pampa_assessment.hub, src/pampa_assessment/hub.py -->
