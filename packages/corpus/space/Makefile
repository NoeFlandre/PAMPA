.PHONY: check lint type test crap

# The Space is its own project (Python 3.12, as ZeroGPU runs it), with its own environment.
export UV_PROJECT_ENVIRONMENT := .venv

check: lint type crap  ## Everything CI runs

lint:
	uv run ruff format --check .
	uv run ruff check .

type:
	uv run ty check corpus_explorer explorer_base app.py

test:
	uv run pytest -q -n 4 --cov --cov-report=term-missing:skip-covered --cov-report=json:coverage.json --cov-fail-under=100

crap: test
	uv run --project .. python -m pampa_common.crap coverage.json 6  # the parent's environment: pampa-common needs 3.13
