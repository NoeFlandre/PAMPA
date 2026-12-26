# Development

The same toolchain and gates as the other PAMPA packages: [uv](https://docs.astral.sh/uv/),
[ruff](https://docs.astral.sh/ruff/) with every rule, [ty](https://docs.astral.sh/ty/), and tests first.

| Gate | Command | Bar |
|---|---|---|
| Format and lint | `make lint` | ruff clean; no typo (typos); no dead code (vulture), no duplicates (pylint), every import declared (deptry) |
| Types | `make type` | ty, warnings as errors |
| Tests | `make test` | 100 % line and branch coverage |
| Function risk | `make crap` | every function CRAP < 6 |
| Mutation | `make mutate`, nightly | score at or above `MUTATION_FLOOR` (Makefile), which only goes up |
| Links and examples | `make links` and `make examples` at the root, weekly (`.github/workflows/readers.yml`) | every link of the website, the READMEs and the dataset cards opens, and their code examples run |
| Docs | `make docs` | `mkdocs build --strict` |

## Releasing

1. Bump `version` in `pyproject.toml` in a pull request; merge it.
2. Run the Release workflow on `main`: it tags `vX.Y.Z` and publishes the release.
3. In each package, run `uv lock` and open a pull request.
