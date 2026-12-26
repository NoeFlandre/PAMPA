# 0001. All Hub access goes through `pampa_common.hub`

Status: Accepted (2026-12-26). It replaces record 0001 of the Corpus, the Assessment and Photos.

## Context

Each package had its own code for the Hugging Face Hub, with its own retries, pace and token. The three copies
differed, and each had gaps:

- A commit whose answer was lost was sent again. That failed on a file already deleted, or opened a second
  pull request.
- A download that got no answer was reported by `huggingface_hub` as a missing file, so it was never tried
  again.
- A stalled connection held a job until its end, because `huggingface_hub` sets no time limit.
- A pull request that takes several commits could be merged after the first one.
- Some code could still merge a pull request or move a tag, although only the owner of a dataset does that.

## Decision

- Only `pampa_common.hub` imports `huggingface_hub`. A package keeps a small module for what is its own: its
  data contracts, or the parts of a release.
- Every write goes to a pull request. A commit to a branch is refused before it is sent, and there is no code
  to merge, tag or delete a repository.
- Before a commit is sent again, the pull request's files are compared with it. If they are the same, the
  commit had landed.
- A folder is one commit. A pull request that needs several is a draft until the last one.
- Each process spaces its file requests, at half of the account's limit. Failures are waited out by
  `pampa_common.retry`.
- The tests use a fake Hub (`shared/fake_hub.py`) behind the real client. It can refuse a request, drop the
  connection before the Hub acts, or lose the answer after.

`.github/scripts/one-door.sh` checks this, and `one-door.txt` beside it lists the few exceptions with their
reason. The Spaces are one: each is a project of its own, which only reads.

## Consequences

- A rate limit, a retry or a new version of `huggingface_hub` is handled in one place.
- A new kind of Hub call needs a method in `pampa_common.hub` first, with a test against the fake Hub.
- The jobs that pin a commit of `packages/common` (the caption environments of Photos) get a change to the
  module only when their pin moves.
