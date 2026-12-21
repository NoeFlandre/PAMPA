# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| The SGLang engine and the chat-template tokenizer (`label/engine.py`, `label/tokenizer.py`) are outside coverage. | They need a GPU and the real model; CI has neither. | A short canary job on Grid'5000 before each labelling run. The complexity cap (5) keeps their CRAP score under 6 untested. |
| The explorer Space (`space/`) has its own environment on Python 3.12. | The Spaces Gradio runtime pins its Python. | Move it to the package's Python when the Space runtime offers 3.13. `make space` runs the same checks on it. |
| `label/jobs.py` calls `huggingface_hub` itself instead of going through `pampa_corpus.hub`. | It predates the import-linter contract that keeps every other module off the Hub library. | Move its Hub calls into `hub.py`, then add the module to that contract in `pyproject.toml`. |
