# Land-use relevance benchmark

This benchmark picked the models that label every sentence of the PAMPA Corpus as relevant to land use or not
([ADR 0003](https://github.com/NoeFlandre/PAMPA/blob/main/packages/corpus/docs/adr/0003-lfm-relevance-judge.md)).
3 runs (39 generative, 13 scoring) label the same 300 human-labelled English sentences and their
machine translations into 84 more languages, so 25,500 items per run.

A sentence is `yes` if it says something visible from above about its place, such as vegetation, water,
terrain, buildings, roads, mining or managed land. It is `no` if it is only about history, administration,
people or events.

## Results

Each metric is computed per language, then averaged over the 85 languages. Unparsed is the share of outputs
with no `yes` or `no`. The run in bold labels the corpus. The corpus's second labeller, Gemma 4 E4B, labels
with thinking and sampling, while its row here is greedy without thinking
([#514](https://github.com/NoeFlandre/PAMPA/issues/514)).

| Run | Balanced accuracy | F1 | MCC | Precision | Recall | Unparsed |
|---|---:|---:|---:|---:|---:|---:|
| **LiquidAI/LFM2.5-2.6B+DSpark-throughput-b16** | 0.7744 | 0.8100 | 0.5600 | 0.7500 | 0.8800 | 2.4% |
| org/a | 0.7000 | 0.8000 | 0.5000 | 0.7000 | 0.9000 | 0.0% |
| org/scorer | 0.6000 | 0.6000 | 0.2000 | 0.6000 | 0.7000 | 0.0% |

![Balanced accuracy against model size](plots/pareto.png)

*Balanced accuracy against total parameters. A runtime variant repeats its model and has no point.*

## Files

| File | One row per | Rows | Holds |
|---|---|---:|---|
| `items.parquet` | item | 25,500 | sentence, language, gold `label`, place and source |
| `runs.parquet` | run | 3 | settings, metrics averaged over languages (`*_macro`), runtime totals, and for scoring models the best thresholds and the full sweep (`thresholds`, 1,200 rows) |
| `scores.parquet` | run and language | 4,420 | metrics, confusion counts, 95% bootstrap intervals (`*_ci95`), McNemar test against the best run of that language, device and timings |
| `predictions.parquet` | run and item | 1,326,000 | `predicted`, `raw_output`, `truncated` and runtime telemetry |
| `plots/pareto.png` | | | the figure above |

`run` links the tables. `item_id` links predictions to items, whose `label` is the expected answer. A run name
is its model plus a runtime variant (`@sglang-throughput-b16`, `+DSpark-throughput-b16`, `@logprob`).

```python
import polars as pl

base = "hf://datasets/NoeFlandre/PAMPA-Corpus/benchmarks/relevance"
runs = pl.read_parquet(f"{base}/runs.parquet").sort("balanced_accuracy_macro", descending=True)
items = pl.read_parquet(f"{base}/items.parquet")
predictions = pl.read_parquet(f"{base}/predictions.parquet").join(items, on=["item_id", "language"])
```

## Gold set

300 English sentences, 100 each from OSM descriptions, websites and Wikipedia. One person labelled them all.
A model then flagged 42 disagreements, which were reviewed again, and 16 labels changed (13 `no` to `yes`,
3 `yes` to `no`). That gives 160 `yes` and 140 `no`. gpt-5.6-luna (max reasoning, Codex harness) translated
only `sentence`, so every translation keeps the English label. A map of the 300 places is at
[tag v5.2](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/blob/v5.2/benchmarks/relevance/reports/v3-world-distribution.png).

## Method

**Generative models** read the prompt below with greedy decoding, seed 0, `max_new_tokens=4096` and
`bfloat16`. The verdict is the last standalone `yes` or `no` of the output. `unsloth/Qwen3.8-27B-GGUF@UD-IQ2_XXS`
runs the `UD-IQ2_XXS` GGUF quant through llama.cpp with the same prompt and settings.

<details><summary>Generative prompt (the sentence replaces <code>{}</code>)</summary>

```text
Classify whether the TARGET SENTENCE contains information about the target place that could help characterize its land use, land cover, or geographic environment from remote sensing, either directly or through observable proxies.

Return exactly one token: yes or no.

Answer yes for information about vegetation, agriculture, forests, water, soil or surface, terrain, buildings, settlements, infrastructure, transport networks, mining, managed land, or other human or natural features with a spatial or remotely detectable signature.

Answer no for information only about history, administration, people, events, demographics, economy, navigation, or activities with no meaningful land-use, land-cover, or remotely detectable implication.

Output only the lowercase token yes or no.

TARGET SENTENCE: {{}}
```

</details>

**Scoring models** give each item a score from 0 to 1 and a fixed rule turns it into a verdict, with no tuned
threshold. All use batch 16 and seed 0, in `bfloat16` except `fastino/gliner2.5-multi-v1` (`float32`) and
`convaiinnovations/laya-multilingual` (dtype per row of `scores.parquet`). Revisions and sequence lengths are
in `runs.parquet`.

| Model | Score | Yes when |
|---|---|---|
| Alibaba-NLP/gte-multilingual-reranker-base | sigmoid of the relevance logit | score ≥ 0.5 |
| Qwen/Qwen3-Reranker-0.6B and 4B | next-token P(yes) and P(no) | P(yes) is larger |
| mixedbread-ai/mxbai-rerank-base-v2 | sigmoid(1-logit minus 0-logit minus 4.5) | score ≥ 0.5 |
| convaiinnovations/laya-multilingual | `noul` yes probability (4 questions per call) | score ≥ 0.5 |
| LiquidAI/LFM2.5-2.6B@logprob | first-token P(yes) and P(no) on the generative prompt | P(yes) is larger |
| BalaRajesh1/mmbert-small-nli, MoritzLaurer/bge-m3-zeroshot-v2.0, MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 | entailment probability | score ≥ 0.5 |
| fastino/gliner2.5-multi-v1, knowledgator/gliclass-multilang-mini | label confidence | score ≥ 0.5 |
| knowledgator/gliclass-multilang-ultra | sigmoid of the yes label, multi-label mode | score ≥ 0.5, ties yes |
| LiquidAI/d1-3B | official `system_one_batch`, one `noul` question per sentence | P(yes) > 0.5, ties no |

The rerankers read the input below. The NLI and label models take the sentence as premise and the hypothesis
"This sentence contains information useful for inferring the land use or land cover of the associated
geographic place."

<details><summary>Reranker input (the sentence replaces <code>{}</code>)</summary>

```text
<Instruct>: Judge whether the Document carries information about its target place that could help characterize land use, land cover, or the geographic environment from remote sensing, either directly or through observable proxies. Answer yes for vegetation, agriculture, forests, water, soil or surface, terrain, buildings, settlements, infrastructure, transport networks, mining, managed land, or other human or natural features with a spatial or remotely detectable signature. Answer no for information only about history, administration, people, events, demographics, economy, navigation, or activities with no meaningful land-use, land-cover, or remotely detectable implication.
<Query>: Does this sentence carry land-use, land-cover, or geographic-environment signal observable from remote sensing?
<Document>: {{}}
```

</details>

Each scoring model's best threshold below was picked on these same labels, so it is an upper bound, not a
held-out result. ROC-AUC needs no threshold. d1-3B has no sweep.

| Model | MCC @ threshold | F1 @ threshold | Balanced accuracy @ threshold | Precision @ threshold | Recall @ threshold | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| org/scorer | 0.2897 @ 1e-05 | 0.2897 @ 1e-05 | 0.2897 @ 1e-05 | 0.2897 @ 1e-05 | 0.2897 @ 1e-05 | 0.7051 |

## Notes

- **LiquidAI/d1-3B** runs all 85 languages although its card lists 16. Its 861 items scored `0.500000` are
  all `no`, and replaying the stored scores with P(yes) > 0.5 gives back all 25,500 verdicts.
- **knowledgator/gliclass-multilang-ultra** was trained on 20 languages, so 65 results are cross-lingual.
  Inputs are 29 to 212 tokens, under its 512 cap, and none is truncated.
- These two runs were published apart. Their code commits (`53608400649507118903868ec571746f91d734ea`,
  `98f9e9d230287034c4650d076e196693b26e72bd`), environments (Python 3.12.14, PyTorch 2.14.0+cu130,
  Transformers 5.17.0, GLiClass 0.1.20, A100 OAR jobs 2075413 and 2075414) and gold set
  (`NoeFlandre/landuse-sentence-relevance-golden-human-set@d431a6c522b3c3a616e4f3d2814906c3011843e7`, SHA-256
  `7ab151eb5515a46f3a1c10b4f7df06bd53166db503790747f0f753cff43ee5f0`) are in their manifests
  (`liquidai-d1-3b-20261013T1022Z`, `gliclass-ultra-20261013-v1`) in
  [`reports/` at tag v5.2](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v5.2/benchmarks/relevance/reports).
- **Log-probabilities against generation** for LFM2.5-2.6B

  | Method | F1 | MCC | Unparsed | ROC-AUC | GPU hours | ms per item |
  |---|---:|---:|---:|---:|---:|---:|
  | generation | 0.8029 | 0.5352 | 0.0042 | | 40.11 | 5663.1 |
  | log-probabilities | 0.6965 | 0.0191 | 0.0 | 0.7773 | 0.06 | 9.0 |

  On one A100 (en, fr and zh), generation took 2462 s and log-probabilities 7.1 s (349x faster).
- **Speed and hardware.** Devices and runtimes differ, so compare speed only within one runtime, mode and GPU.
  The GPU can change verdicts. LFM2.5-2.6B with SGLang changed 474 of 4,500 verdicts between an A40 and an
  RTX 6000 Ada, LFM2.5-8B-A1B 31 of 300 across GPU types, VL-3B with SGLang 158 of 25,500 between an RTX A6000
  and an RTX 6000 Ada (0 with DSpark on one GPU). Throughput mode against batch 1 changed 2 of 300 VL-3B English
  verdicts. Continuous batching in Transformers fails on LFM2 with an `Invalid group type` error.
- **DSpark** is the speculative-decoding draft of the LFM2.5 models. With greedy decoding it should match the
  SGLang run, but only 1.2B and VL-3B do, over 25,500 items each.

  | Model | SGLang tokens/s | DSpark tokens/s | Speed-up | Verdicts that differ | Texts that differ |
  |---|---:|---:|---:|---:|---:|
  | LFM2.5-1.2B-Instruct | 436.31 | 368.66 | 0.84x | 0 | 0 |
  | LFM2.5-2.6B | 745.47 | 1624.44 | 2.18x | 3004 | 24962 |
  | LFM2.5-8B-A1B | 653.56 | 951.41 | 1.46x | 4641 | 25029 |
  | LFM2.5-VL-3B | 175.03 | 151.9 | 0.87x | 0 | 0 |

## Provenance

The benchmark ran from `NoeFlandre/benchmark-llms-landuse-relevance`, kept as a git bundle at
[tag v4.0.2](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v4.0.2/provenance/code). It is not
in the PAMPA repository yet ([#515](https://github.com/NoeFlandre/PAMPA/issues/515)). `pampa_corpus.relevance_benchmark`
laid out these files from the v5.2 reports and checks that no value was lost
([#524](https://github.com/NoeFlandre/PAMPA/issues/524)).

## License

Sentences come from OpenStreetMap ([ODbL 1.0](https://opendatacommons.org/licenses/odbl/)), Wikipedia
([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) and third-party websites, whose text stays
with each site. Runs, predictions and scores are outputs of this project.
