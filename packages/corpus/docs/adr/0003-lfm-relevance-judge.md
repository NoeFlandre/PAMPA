# 0003. LFM2.5 with its DSpark draft judges land-use relevance

Status: Accepted (2026-12-08)

## Context

About 97 million sentences need a yes or no answer: does the sentence describe land use, land cover or an
environment seen by remote sensing? The judge must be accurate, cheap enough for the abaca GPUs and exactly
reproducible.

## Decision

- The judge is `LiquidAI/LFM2.5-2.6B` with its DSpark draft on SGLang, chosen on
  [`benchmarks/relevance/`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/main/benchmarks/relevance)
  (52 runs, 25,500 sentences in 85 languages).
- The benchmark's model and draft revisions, prompt (by its SHA-256), greedy sampling, token budget and parser
  are reused verbatim (`label/config.py`, `label/prompt.py`, `label/parse.py`); tests pin them.
- Each labelling is a round, named from the model and the prompt hash, in its own folder (`labels/<model>/`). A
  second judge (Gemma) is a second round, side by side, and changes nothing in the first.

## Consequences

- A label is reproducible from its round's name and the commit recorded in `labels/rounds.json`.
- Settings that only change speed (`MAX_RUNNING_REQUESTS`) are kept apart from those that change the output.
- A better model means a new round, not an edit of the current one; `label.attach.CURRENT` names the round
  that `landuse` reads.
- The engine and tokenizer need a GPU, so they are outside the unit tests' coverage (see [Tech debt](https://noeflandre.github.io/PAMPA/common/tech-debt/)).
