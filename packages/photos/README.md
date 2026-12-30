# PAMPA Photos

[![CI](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml?query=branch%3Amain)
[![License: MIT](https://img.shields.io/github/license/NoeFlandre/PAMPA?color=blue)](LICENSE)
[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](pyproject.toml)
[![Dataset on the Hub](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-PAMPA--geotagged--photos-yellow)](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://noeflandre.github.io/PAMPA/photos/)
[![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](../../CODE_OF_CONDUCT.md)

![How the dataset is made](dataset/assets/pipeline.svg)

Recovers the photos behind the public links of the geotagged photo table of the PAMPA Corpus, stores them as
Parquet on the Hugging Face Hub, and describes each one: a SigLIP2 embedding, a landscape score, two one-paragraph
captions (Gemma 4 E4B-it and LFM3-VL-2B) and their Harrier embeddings. All the heavy work runs on
[Grid'5000](https://www.grid5000.fr).

- Dataset: [`NoeFlandre/PAMPA-Photos`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos)
- The list of photos: the `index` of that dataset, which is public. The larger table it was chosen from is private,
  see [what cannot be rebuilt](docs/pipeline.md#start-from-the-published-photos)

What is done and what is next: [docs/status.md](docs/status.md).

## Usage

Requires [uv](https://docs.astral.sh/uv/). The command is `pampa-photos`; the steps, in order, are on
[How it's built](docs/pipeline.md), and the jobs that run them on [Grid'5000](docs/grid5000.md).

The CPU steps, from a checkout:

```bash
uv sync
export PHOTOS_REPO=<you>/<your dataset> PHOTOS_WORK=/path/to/work HF_TOKEN=...
export PHOTOS_PR="$(uv run pampa-photos open-pr "New photos")"  # one pull request for all the steps
uv run pampa-photos manifest
uv run pampa-photos fetch --source flickr --workers 16
uv run pampa-photos embed --source flickr
uv run pampa-photos index
uv run pampa-photos card
uv run pampa-photos verify
```

`uv sync` also installs the development tools. `uv sync --no-dev` installs only what most commands need, about
460 MB on Linux. Each extra adds the libraries of a few commands, for example `uv sync --no-dev --extra figures`
(then `uv run --no-dev --extra figures`):

| Extra | Adds | Size |
| --- | --- | --- |
| `figures` | the maps and figures: `maps`, `landscape-mosaic`, `caption-agreement`, `caption-counts`, `caption-pca` | 60 MB |

The steps that embed photos or captions also need the `embed` group.

## Development

```bash
make check     # lint, types, import boundaries, dependencies, dead code, tests at 100% coverage, CRAP < 6, docs
make mutate    # mutation testing with mutmut, and its floor
make card      # the dataset card on the Hub against the Hub files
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

The code is released under the [MIT License](LICENSE). Every photo in the dataset keeps its own license, given per row and on the dataset card.
