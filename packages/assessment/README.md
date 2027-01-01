# PAMPA Assessment

[![CI](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml?query=branch%3Amain)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/PAMPA?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-PAMPA--Corpus--Assessment-yellow)](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/PAMPA/assessment/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](../../CODE_OF_CONDUCT.md)

![How the corpus and the photo captions are scored](src/pampa_assessment/assets/pipeline.svg)

Measures how much the [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) and the
[PAMPA photo captions](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) tell about the
place they describe. An LLM (Qwen3.5-9B) reads one sentence or one caption and names the land classes of the place,
scored against two maps: the EUNIS habitat map, at three levels of its hierarchy, and ESA WorldCover 2021. A
nearest-neighbour vote over the text embeddings, with test regions held out, is the second method; a one-word
baseline is the floor. Every score carries a 95% bootstrap interval.

The pools compare the corpus' land-use labels (sentences labelled relevant or not, by LFM2.5 and by Gemma), original
text against its English translation, and the two photo captioners. Results, per pool and per method, are in
[`NoeFlandre/PAMPA-Assessment`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment).
Method and Grid'5000 runbook: [docs/evaluation.md](docs/evaluation.md).

## Usage

Requires [uv](https://docs.astral.sh/uv/). The command is `pampa-assessment`:

```bash
uv sync
uv run pampa-assessment --help
```

`uv sync` also installs the development tools. `uv sync --no-dev` installs only what most commands need, about
270 MB on Linux. Each extra adds the libraries of a few commands, for example `uv sync --no-dev --extra figures`
(then `uv run --no-dev --extra figures`):

| Extra | Adds | Size |
| --- | --- | --- |
| `figures` | the maps and charts: `finalize`, `dispatch`, `redraw-maps`, `refresh-card` | 90 MB |
| `location` | the location-only neighbours: `knn-geo` | 110 MB |
| `labelling` | the true classes, from the EUNIS and WorldCover rasters: `prepare-worldcover`, `prepare-photos`, `prepare-photos-worldcover`, `label-corpus-eunis`, `label-corpus-worldcover` | 130 MB |
| `rebuild` | the weekly check that some published pools can be made again: `rebuild-check`, which also needs `location` and `labelling` | 190 MB |

The `gpu` extra is for the GPU jobs, whose image installs every extra.

Every step is one command (`pampa-assessment <command> --help` lists its options). Exit
codes: 0 done, 1 failed (the reason is printed, and `--details` before the command shows all of it), 2 usage error.

Only the language model and the embeddings need a GPU. Every other step runs
[on a computer with 16 GB of memory](docs/evaluation.md#on-a-normal-computer).

The model runs on GPU nodes of Grid'5000, from the container image that CI pushes to
[`cr.hf.co/noeflandre/pampa-assessment`](https://huggingface.co/containers/NoeFlandre/pampa-assessment)
on every merge to main (`docker pull cr.hf.co/noeflandre/pampa-assessment:<commit>`); see
[Grid'5000 jobs](https://noeflandre.github.io/PAMPA/common/abaca/#container-images).

## Development

```bash
make sync    # install dependencies
make check   # lint, types, import boundaries, dependencies, dead code, tests at 100% coverage, CRAP < 6, docs
make hero    # redraw the eval pipeline at the top of the card (Node; see ../common/tools/hero)
```

The layout of the code is in [docs/development.md](docs/development.md), and what each check wants in the
[shared page](../common/docs/development.md).

How to report a problem, set up and send a pull request: [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Part of PAMPA

This package is one of the four in the [PAMPA monorepo](../../README.md), which explains how they fit
together.

## Citation

If you use this code or its dataset, please cite it; see [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). The dataset has its own license, given on its card on the Hub.
