# Development

The checks, the tests and the rules on tables and cards are the same in every package:
[Development](https://noeflandre.github.io/PAMPA/common/development/). This page holds what is only for the Assessment.

## Layout

A step imports only the steps before it (`make imports`).

| Folder of `src/pampa_assessment/` | What it holds |
|---|---|
| `prepare/` | the pool, its sample, the true classes |
| `answer/` | the language model, on GPU workers |
| `score/` | the answers against the true classes |
| `neighbours/` | the nearest neighbours of a text or a place |
| `publish/` | tables, cards, maps, charts, checks of a version |
| `cli/` | the command line |
| the root | the settings, the files on the Hub, the map legends, the tables and their contracts |

## Rules

- **Contracts.** Before the publish commit: one row per `id` (and per `k` for the neighbours), no empty place, coordinates
  on the globe, scores between 0 and 1, and the ends of each interval in order.
- **End to end.** `tests/test_end_to_end.py` runs 300 sentences from the pool to the publish commit, with only the model
  replaced, then again with an item delivered twice, which the contracts refuse.
- **Rebuild check.** `make rebuild-check` makes three published pools again, every week and on pull requests that change
  the code of their steps: the true classes of Estonia from the maps, the order of the sample, the test regions, the
  neighbours by location, the votes and every score. The model's answers and the neighbours by text need a GPU, so they
  are taken as published. The tests per place are left out, because their neighbours depend on polygon ids that were corrected
  after the run.
- **Scores.** The fast scores are compared with F1 counted text by text (`counted_scores` in `tests/support.py`).
- **Types of identifiers.** `identifiers.Revision` is a pinned commit and `identifiers.Cell` an H3 cell.
- **The root card is written by hand**, in a pull request on the Hub: no command sends its text.
