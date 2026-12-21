# Translation benchmark (`benchmarks/translation/`)

The benchmark that chose NLLB-200 3.3B to translate the PAMPA Corpus into English. 17 open models
translate five public test sets from the corpus languages into English, and each translation is scored
against its human reference. The code that produced every file here is `pampa_corpus.translation_benchmark`
in the [PAMPA repository](https://github.com/NoeFlandre/PAMPA).

## Results

Every model is scored on the same 10 segments in 2 languages: those all 17 models
translated. A score is the mean over languages of the model's mean in each language, so each language counts
once. ↑ marks a metric where higher is better, ↓ one where lower is better. Failures is the share of segments
failing any check (see [Method](#method)). Best in counts the languages where the model has the highest chrF++.

| Model | Parameters | chrF++ ↑ | COMET-22 ↑ | MetricX-24 ↓ | Failures | Best in |
|---|---:|---:|---:|---:|---:|---:|
| TranslateGemma 4B | 4.3B | 56.0 | 0.960 | 3.40 | 0.0% | 1 |
| TranslateGemma 27B | 27.4B | 55.0 | 0.950 | 3.50 | 0.0% | 0 |
| TranslateGemma 12B | 12.2B | 54.0 | 0.940 | 3.60 | 0.0% | 0 |
| Tower+ 2B | 2.6B | 53.0 | 0.930 | 3.70 | 0.0% | 0 |
| **NLLB-200 3.3B** | 3.3B | 52.0 | 0.870 | 4.30 | 0.0% | 1 |
| Tiny Aya Global | 3.3B | 52.0 | 0.920 | 3.80 | 0.0% | 0 |
| Qwen3.8 27B | 27.8B | 51.0 | 0.910 | 3.90 | 0.0% | 0 |
| Qwen3.5 4B | 4.7B | 50.0 | 0.900 | 4.00 | 0.0% | 0 |
| PLaMo 3 Translate 8B | 8.5B | 49.0 | 0.890 | 4.10 | 0.0% | 0 |
| PLaMo 3 Translate 2B | 2.9B | 48.0 | 0.880 | 4.20 | 0.0% | 0 |
| Hy-MT2 7B | 8.0B | 46.0 | 0.860 | 4.40 | 0.0% | 0 |
| Hy-MT2 30B-A3B | 30.1B | 45.0 | 0.850 | 4.50 | 0.0% | 0 |
| HY-MT1.5 1.8B | 2.0B | 44.0 | 0.840 | 4.60 | 0.0% | 0 |
| Gemma 4 E4B | 8.0B | 43.0 | 0.830 | 4.70 | 0.0% | 0 |
| Gemma 4 31B | 31.3B | 42.0 | 0.820 | 4.80 | 0.0% | 0 |
| Gemma 4 26B-A4B | 25.8B | 41.0 | 0.810 | 4.90 | 0.0% | 0 |
| Gemma 3 27B | 27.4B | 40.0 | 0.800 | 5.00 | 0.0% | 0 |

*Table: each model on the same segments, highest chrF++ first. NLLB-200 3.3B, the corpus's model, in bold.*

The figure places each model's three scores against its size. A model is on the Pareto frontier when no
smaller model scores better.

![Each metric against model size, with its Pareto frontier](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/resolve/main/benchmarks/translation/plots/pareto.png)

*Figure: chrF++, COMET-22 and MetricX-24 against total parameters (log scale), better upward in every panel.
Green points and lines are the Pareto frontier, the ring is NLLB-200 3.3B.*

The test sets differ: FLORES+ and NTREX-128 were written in English and translated out of it, WMT22 and
WMT23 were written in the source language, and Tatoeba holds short sentences written by volunteers.

| Model | FLORES+ | NTREX-128 | Tatoeba | WMT22 | WMT23 |
|---|---:|---:|---:|---:|---:|
| TranslateGemma 4B | 56.0 | 56.0 | 56.0 | 56.0 | 56.0 |
| TranslateGemma 27B | 55.0 | 55.0 | 55.0 | 55.0 | 55.0 |
| TranslateGemma 12B | 54.0 | 54.0 | 54.0 | 54.0 | 54.0 |
| Tower+ 2B | 53.0 | 53.0 | 53.0 | 53.0 | 53.0 |
| **NLLB-200 3.3B** | 52.0 | 52.0 | 52.0 | 52.0 | 52.0 |
| Tiny Aya Global | 52.0 | 52.0 | 52.0 | 52.0 | 52.0 |
| Qwen3.8 27B | 51.0 | 51.0 | 51.0 | 51.0 | 51.0 |
| Qwen3.5 4B | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 |
| PLaMo 3 Translate 8B | 49.0 | 49.0 | 49.0 | 49.0 | 49.0 |
| PLaMo 3 Translate 2B | 48.0 | 48.0 | 48.0 | 48.0 | 48.0 |
| Hy-MT2 7B | 46.0 | 46.0 | 46.0 | 46.0 | 46.0 |
| Hy-MT2 30B-A3B | 45.0 | 45.0 | 45.0 | 45.0 | 45.0 |
| HY-MT1.5 1.8B | 44.0 | 44.0 | 44.0 | 44.0 | 44.0 |
| Gemma 4 E4B | 43.0 | 43.0 | 43.0 | 43.0 | 43.0 |
| Gemma 4 31B | 42.0 | 42.0 | 42.0 | 42.0 | 42.0 |
| Gemma 4 26B-A4B | 41.0 | 41.0 | 41.0 | 41.0 | 41.0 |
| Gemma 3 27B | 40.0 | 40.0 | 40.0 | 40.0 | 40.0 |

*Table: chrF++ of each model on each test set, mean over the test set's languages.*

## Why NLLB-200 3.3B

NLLB-200 3.3B ranks 5 of 17 on chrF++, 10 on COMET-22 and
10 on MetricX-24. It is 4.0 chrF++ below the best model, TranslateGemma 4B
(4.3B), with 11% of the largest model's parameters, and has the highest chrF++ in
1 languages. A translation model of that size runs on CTranslate2 over the corpus's
73 million sentences at a fraction of the cost of the larger LLMs. The neural metrics rank it lower than
chrF++ does: a larger LLM would give better translations at a higher cost.

## Method

- **Test sets**: FLORES+ devtest, NTREX-128, Tatoeba, WMT22 and WMT23, from each corpus language into
  English, read at pinned revisions. A language is scored on the test sets that have it.
- **Decoding**: greedy, seed 0. A translation may generate three times its source's tokens, at least 32 and
  at most 2,048. LLMs run on vLLM 0.33.0 in bfloat16, each with its card's translation prompt or a plain
  instruction, and thinking off. NLLB-200 3.3B runs exactly as it translates the corpus: CTranslate2 in
  float16, the corpus's language codes (Chinese by script, Serbian Latin written in Cyrillic), at most 1,020
  output tokens. NLLB does not know West Frisian, so it has no translation for it and the tables above leave
  West Frisian out.
- **Metrics**: chrF++ (sacrebleu, per segment), COMET-22 (`Unbabel/wmt22-comet-da`) and MetricX-24
  (`google/metricx-24-hybrid-xl-v2p6`), both with the reference. COMET-22 and MetricX-24 only score the
  languages their models were trained on: 78 of the 87.
- **Failures**: the corpus's own checks. A translation is empty, loops (a run of up to 5 words repeated 4
  times), has a length ratio outside 0.33 to 3 in words, copies its source, or is not English for GlotLID v3.
  The length check counts words, so it also flags many correct translations from Chinese and Japanese, which
  have few spaces.

## Data

- `scores/<model>/<test set>.parquet`: one row per segment and model. `source` and `reference` come from the
  test set, `hypothesis` is the model's English (`raw_hypothesis` before any reasoning it wrote is removed).
  Then the scores (`chrf_pp`, `comet22`, `metricx24`), the detected language and failure flags, and the run's
  provenance: `model_revision`, `prompt_template`, `prompt_version`, `dtype`, `backend`, `software`, `gpu`,
  `node`, `job_id`, `code_commit`, `generated_at`.
- `plots/pareto.png`: the figure above.

170 rows in all. Source and reference text are included so that each file stands alone. Their test set's
licence applies to them.

## Considerations for using the data

* **Test sets, not the corpus.** Scores come from public test sets, whose text is cleaner and more general
  than the corpus's. A model's rank on the corpus itself may differ.
* **Contamination.** The test sets are public, and some models may have seen them in training, which would
  raise their scores.
* **Automatic metrics.** chrF++, COMET-22 and MetricX-24 approximate human judgement. Small gaps between
  models are within their noise. No translation was rated by a person.
* **Uneven languages.** The test sets cover the corpus languages unevenly, so a language's mean may rest on
  few segments.

## License

* Source and reference text keep their test set's licence: FLORES+
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), Tatoeba
  [CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/), NTREX and WMT as their dataset cards
  state.
* Translations are machine output of the models named in each row, produced for research. Each model's
  licence applies to its use.
* To have content removed, open a discussion on the PAMPA-Corpus repository.

## Changelog

Each row is a change a reader of this card would notice, newest first.

| Date | Change |
|---|---|
| 2026-12-18 | Rerun and rescored: NLLB-200 3.3B as the corpus runs it (its source codes were wrong in 6 languages), Qwen3.8 27B rows generated with thinking on, rows generated in float16 by bfloat16 models, and the Tatoeba Turkish and Thai segments 12 models never translated. Rows stored twice removed. Every model compared on the same segments, each language counted once. Hypothesis-only `results/` and per-job `manifests/` removed: `scores/` holds both. |
| 2026-12-09 | Moved into PAMPA-Corpus under `benchmarks/translation/`, files unchanged |
| 2026-11-13 | First translations and scores |

*Table: the card's changes, by date.*

## Citation

Cite the PAMPA Corpus, as its [card](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) shows.
