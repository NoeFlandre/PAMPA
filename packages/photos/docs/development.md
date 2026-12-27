# Development

```bash
make check     # every check below, as CI runs it
make mutate    # mutation testing with mutmut, and its floor
make card      # the dataset card on the Hub against the Hub files
```

| Check | Tool | What it enforces |
|---|---|---|
| Format and lint | ruff, every rule (`select = ["ALL"]`) | one style; Google docstrings; complexity at most 5 per function; `huggingface_hub` only in `pampa_common.hub`, where every write goes to a pull request (checked by `.github/scripts/one-door.sh`) |
| Types | ty, every rule an error | every signature typed, `Any` only for raw JSON and Hub rows |
| Architecture | import-linter (`make imports`) | layers (command line, Hub client, shared basics), no import cycle, torch, transformers and vLLM only in the GPU steps |
| Dependencies | deptry (`make deps`) | every import declared, every declared dependency used |
| Dead code | vulture, twice | unused code, then code that only the tests use |
| Duplicates | pylint duplicate-code | no copied blocks of 4 lines or more |
| Spelling | typos (`make spelling`) | no typo in code, docs or comments; licence and cluster names listed in `pyproject.toml` |
| Workflows | zizmor (`make workflows` at the root) | least-privilege permissions, no persisted checkout credentials, pinned actions |
| Shell scripts | ShellCheck (`make workflows` at the root) | every `.sh` of the repository, following the files it sources |
| Tests | pytest, warnings as errors | 100% branch coverage, no network |
| Job scripts | `make rehearse` | every script of `scripts/g5k/` runs on a [fake Grid'5000](https://github.com/NoeFlandre/PAMPA/blob/main/packages/common/docs/development.md#rehearsing-the-grid5000-jobs), and a killed job loses nothing |
| Properties | Hypothesis (`tests/test_properties.py`) | rules that hold for any input: every cell the map shows keeps a photo of each of its platforms, the cap keeps exactly its quota, counts and caption means cover every photo |
| Commands | `tests/commands/` | every command but `dispatch` (rehearsed with the job scripts) runs from start to finish on a tiny dataset that they build themselves, with a fake Hugging Face on disk (`common/shared/rehearsal/in_process.py`) and stand-ins for the model libraries. A command that can be long must [say where it is](https://github.com/NoeFlandre/PAMPA/blob/main/packages/common/docs/development.md#saying-where-a-long-step-is) |
| End to end | `tests/test_end_to_end.py`, `space/tests/test_smoke.py` | every explorer step on a tiny dataset through to a dry-run publish, and every cell the Space then shows lists a photo; the Space's page is served and a click on a cell reaches its panel through Gradio |
| Browser | `space/tests/test_browser.py`, `space/tests/test_crowd.py` | a robot visitor uses the whole explorer in Chromium, at computer and phone sizes, and five visitors use it at once. Both files are shared with the Corpus Explorer. Bigger crowds on the real data: `packages/common/tools/visitors/` |
| Differential | `space/tests/test_differential.py` | the Space's pooled place means and PCA colours, rewritten for speed, match the code they replaced on random inputs |
| Fast start | `tests/test_startup.py` | the command line loads no library but Typer until a command needs one, so `--help` answers at once |
| Commands page | `make commands-current` | `docs/commands.md` lists the commands as the code has them. `make commands` writes it |
| Risk | `pampa_common.crap` | CRAP score below 6 for every function, the Space's too |
| Data | `contracts.py`, at run time | before any commit, and before the explorer sample is sent: photos named and unique, licensed, stored photos on the globe, landscape scores in [0, 1] |
| Version | `pampa-photos crosscheck`, before each new version | the tables of a version agree with each other and with the card: same photos and files everywhere, countries, captions, flags, Explorer counts ([CONTRIBUTING.md](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md#releases)) |
| Mutation | mutmut, nightly on what changed and on Sundays on everything (`.github/workflows/mutation.yml`) | the share of mutants the tests catch stays at or above `MUTATION_FLOOR` (Makefile), which only goes up. A mutant whose tests hang runs a second time before it counts as caught (`pampa_common.mutation`) |
| Dataset card | nightly (`.github/workflows/card.yml`) | every config of the card matches files on the Hub, the files hold the columns and types that `tables.py` describes, the card's column table is the one made from it, and its headings and table columns match `dataset/card.skeleton`; `pampa_common.card_check` |
| Card structure | `make test` and `card.main` | the template renders the frozen structure of `dataset/card.skeleton`, and `card.main` refuses to upload a card that leaves it, or whose tables and figures lack a legend (an intro paragraph before, an italic `*Table: …*` or `*Figure: …*` caption after; `pampa_common.skeleton.missing_legends`). Only generated numbers change between releases: a new section, heading or column rewrites the skeleton in the same pull request, with the reason (`python -m pampa_common.skeleton write dataset/README.md dataset/card.skeleton`) |

Run them on a Grid'5000 node too, for example in an Abaca CPU job.

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md).

## Layout

| path | what |
|---|---|
| `src/pampa_photos/cli.py` | the command line: `pampa-photos <command>` |
| `src/pampa_photos/config.py` | input and work folders and the token, from the environment |
| `src/pampa_photos/tables.py` | The one description of every published table, read by the card check, the card's column table and the [Tables](tables.md) page. Edit it first to add a column, then run `make tables` |
| `src/pampa_photos/schema.py` | Parquet columns, Hugging Face features (`Image` for the photo bytes), size limits |
| `src/pampa_photos/hub.py` | every read and write on the dataset repo, over `pampa_common.hub`; batched commits |
| `src/pampa_photos/contracts.py` | data contracts every Parquet file keeps before a commit sends it |
| `src/pampa_photos/fetch/manifest.py`, `fetch/landscape.py` | the photos with a public link; the iNaturalist landscape subset |
| `src/pampa_photos/download.py`, `fetch/photos.py` | one download with retries; shards of images |
| `src/pampa_photos/fetch/mapillary_fetch.py` | the mapillary:// photos through the Graph API |
| `src/pampa_photos/embed/images.py`, `embed/landscape_embeddings.py` | SigLIP2 embeddings |
| `src/pampa_photos/embed/landscape_score.py`, `publish/landscape_mosaic.py` | landscape score and its mosaics |
| `src/pampa_photos/caption/worker.py`, `prompts/` | the caption worker and its prompts |
| `src/pampa_photos/caption/caption_embed.py` | Harrier embeddings of the captions |
| `src/pampa_photos/caption/model.txt`, `lfm.txt`, `harrier.txt` | the revisions of the two captioners and of the caption embedder |
| `src/pampa_photos/caption/caption_similarity.py`, `publish/caption_agreement.py`, `publish/caption_counts.py`, `publish/caption_pca.py` | how alike a photo's two captions are, and the card's figures of the captions |
| `src/pampa_photos/g5k/` | Grid'5000: the GPU pools, the captioners, and the settings and Hub commits of the launcher (`pampa_common.dispatch`) |
| `src/pampa_photos/publish/maps.py`, `publish/card.py`, `publish/stac.py`, `publish/verify.py` | maps, dataset card, its STAC Collection, checks on the Hub |
| `src/pampa_photos/publish/crosscheck.py` | the checks across the tables of a version, run before it is published |
| `src/pampa_photos/publish/explorer.py`, `attribution.py` | the sample of the explorer Space; licenses and credits of the photos shown |
| `space/` | the [explorer Space](https://huggingface.co/spaces/NoeFlandre/PAMPA-Photos-Explorer): map, search, caption comparison (its own README). `space/explorer_base/` holds links to what it shares with the Corpus Explorer, in `packages/common/shared/explorer_base/` |
| `src/pampa_photos/curate/shape.py` | the 360° check: `is_360` and its edge score in `flags/` |
| `src/pampa_photos/curate/location.py` | the location and timestamp checks in `flags/` |
| `src/pampa_photos/fetch/index.py`, `fetch/links.py` | the status and the public link of every photo of the source table |
| `src/pampa_photos/curate/cap.py`, `curate/rewrite.py` | density cap, and the removal of photos from every table |
| `src/pampa_photos/curate/private.py` | the images whose license does not allow sharing them, moved to the private repo |
| `src/pampa_photos/layout.py`, `packs.py`, `shards.py` | where each file sits on the Hub, files that pack several shards, the shards a job works on |
| `scripts/g5k/` | job scripts: launcher, caption worker, CPU steps |
| `dataset/TEMPLATE.md` | prose of the dataset card |
| `../common/tools/hero/`, `dataset/assets/pipeline.svg` | the pipeline drawing at the top of the card (Node, SVG, `make hero`) |
| `tests/` | tests, no network (an in-memory hub in `tests/fakes.py`) |
