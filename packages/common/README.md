# pampa-common

[![CI](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml/badge.svg)](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-mkdocs-blue)](https://noeflandre.github.io/PAMPA/common/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

The code and tooling that the PAMPA packages share, written once: the access to the Hugging Face Hub, the Grid'5000
launcher, the maps, the dataset cards and the checks. It supports Python 3.11 and later.

- [What is in it](docs/index.md), module by module
- [The checks](docs/development.md) that every package passes
- [Grid'5000 jobs](docs/abaca.md) and their [launcher](docs/dispatch.md)
- [The names of the columns](docs/vocabulary.md)

## Use

Each package depends on it by path, and takes the `[tools]` extra in its dev group:

```toml
[project]
dependencies = ["pampa-common"]

[dependency-groups]
dev = ["pampa-common[tools]"]

[tool.uv.sources]
pampa-common = { path = "../common", editable = true }
```

The files that every package holds the same (`image.sh`, the Spaces' `explorer_base/`, the tests' `fake_hub.py`,
`killed.py` and `offline.py`) are kept once, in `shared/`, and each package links to them. Each `mkdocs.yml` starts with
`INHERIT: ../common/mkdocs.base.yml`.

How to set up and send a pull request: [CONTRIBUTING.md](../../CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
