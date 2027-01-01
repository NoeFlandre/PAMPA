# Development

The checks, the tests and the rules on tables and cards are the same in every package:
[Development](https://noeflandre.github.io/PAMPA/common/development/). This page holds what is only for the Photos.

## Layout

A step imports only the steps before it (`make imports`).

| Folder of `src/pampa_photos/` | What it holds |
|---|---|
| `fetch/` | which photos to recover, their links and downloads, the status of each |
| `embed/` | the SigLIP2 embeddings and the landscape score |
| `caption/` | the caption worker, the caption embeddings, how alike two captions are |
| `curate/` | what is removed, kept private or flagged |
| `publish/` | maps, figures, card, explorer, checks of a version |
| `g5k/` | the GPU pools, the captioners and the settings of the launcher |
| the root | the command line, the settings, the Hub, the tables and their contracts, the files on the Hub |

`dataset/TEMPLATE.md` is the prose of the card, and `space/` the
[explorer Space](https://huggingface.co/spaces/NoeFlandre/PAMPA-Photos-Explorer).

## Rules

- **Contracts.** Before each commit, and before the explorer's sample is sent: photos are named and unique, licensed, on the
  globe, landscape scores are between 0 and 1, and no image is public that its license does not allow
  ([ADR 0005](adr/0005-closed-licence-images-are-private.md)).
- **Rebuild check.** `make rebuild-check` takes the first shard of each platform and makes its columns again, every week and
  on pull requests that change the code of these steps: sizes, edge scores, 360s, location flags, image vectors, landscape
  scores, flags and similarity of the captions, and the photos in the Corpus polygons of Luxembourg. It needs 9 GB of memory.
  The captions and their vectors need a GPU, so they are taken as published.
- **The two explorers share code.** `space/explorer_base/` holds links to `packages/common/shared/explorer_base/`. A change
  there changes both Spaces, and needs one pull request on each.
- **End to end.** `tests/test_end_to_end.py` runs every step of the explorer on a tiny dataset, and checks that each cell the
  Space then shows lists a photo.
- `card` refuses to send a card that leaves its frozen structure, or a table or figure without its texts.
