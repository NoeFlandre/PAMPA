# Development

The checks, the tests and the rules on tables and cards are the same in every package:
[Development](https://noeflandre.github.io/PAMPA/common/development/). This page holds what is only for the Corpus.

- **Contracts.** Each folder of Parquet files must have all its `train-XXXXX-of-YYYYY` shards and one schema. Where
  present, `id`, `polygon_id`, `text`, `lat`, `lon` and `license` are never empty, ids are unique, coordinates are on the globe
  and licences are known. `pampa_corpus.contracts.enforce` runs before every upload of a whole folder.
- **Rebuild check.** `make rebuild-check` makes Andorra again from its raw inputs and compares it with the published
  rows, in about four minutes ([how to read it](pipeline.md#checking-a-rebuild)). It needs `osmium-tool`. It also runs on pull
  requests that change the rebuild.
- **Grow check.** `make grow-check` splits the stored texts of Andorra again, adds documents again, and compares both with
  the published rows ([what may differ](new-texts.md#checking-the-split-and-the-new-rows)).
- **The two explorers share code.** `space/explorer_base/` holds links to `packages/common/shared/explorer_base/`. A change
  there changes both Spaces, and needs one pull request on each. A new shared file needs a link in each Space.
- **Crowds.** `space/tests/test_crowd.py` sends five visitors at once. Bigger ones are sent
  [by hand](https://github.com/NoeFlandre/PAMPA/tree/main/packages/common/tools/visitors).
- **Types of identifiers.** `hub.Revision` is a pinned commit, never a branch or tag. The Space's `Cell` is an H3 cell. So
  ty catches one passed for another.
- **Mutation testing.** `publish/figures.py` holds only the style of the figures and is left out. Its maths is in
  `publish/geo.py`.
- **Speed.** Use polars throughout, explode list columns before joins, and scan large text columns in streaming.
