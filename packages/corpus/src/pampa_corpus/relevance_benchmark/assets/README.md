# Land-use relevance benchmark (`benchmarks/relevance/`)

The benchmark that chose the models labelling every sentence of the PAMPA Corpus
([ADR 0003](https://github.com/NoeFlandre/PAMPA/blob/main/packages/corpus/docs/adr/0003-lfm-relevance-judge.md)).
{runs} runs, 39 generative and 13 scoring, label the same 25,500 items: 300 human-labelled English sentences
and their translations into 84 more languages. Every run labels every item in all 85 languages.

A sentence is `yes` if it carries a land-use, land-cover or geographic-environment signal, such as vegetation,
water, terrain, buildings, roads, mining or managed land. It is `no` if it is only about history,
administration, people or events.

## Files

Four Parquet tables, one per level, and the Pareto plot.

| File | Rows | One row per | What |
|---|---:|---|---|
| `items.parquet` | 25,500 | item | The gold set: `item_id`, `source_item_id` (shared by the translations of one sentence), `language`, `sentence`, `label`, `polygon_name`, `h3_cell`, `lat`, `lon`, `source`, `region`, `source_url` |
| `runs.parquet` | {runs} | run | The run's settings (model and revision, decoding, decision rule, prompt SHA-256, batch size, runtime, draft model), its metrics averaged over the 85 languages (`*_macro`, with the spread of F1), its runtime totals, and for a scoring model its best thresholds and its whole sweep (`thresholds`, {sweep} rows in all) |
| `scores.parquet` | 4,420 | run and language | The metrics and confusion counts, the 95% bootstrap intervals (`*_ci95`), the McNemar test against the best run in that language (`mcnemar_top_run`, `mcnemar_p_vs_top`), the device, dtype, code commit and timings |
| `predictions.parquet` | 1,326,000 | run and item | `predicted` (the parsed verdict), `raw_output` (the model's text or scores), `truncated`, and the telemetry each runtime wrote (`generated_tokens`, `latency_seconds`, `parse_mode`, draft counts, `score_yes`, `score_no`) |
| `plots/pareto.png` | | | Balanced accuracy against model size |

`run` links the tables, and `item_id` links predictions to items. A run is named by its model with its
runtime variant (`@sglang-throughput-b16`, `+DSpark-throughput-b16`, `@logprob`). The expected label of a
prediction is the `label` of its item.

```python
import polars as pl

base = "hf://datasets/NoeFlandre/PAMPA-Corpus/benchmarks/relevance"
runs = pl.read_parquet(f"{{base}}/runs.parquet").sort("balanced_accuracy_macro", descending=True)
items = pl.read_parquet(f"{{base}}/items.parquet")
predictions = pl.read_parquet(f"{{base}}/predictions.parquet").join(items, on=["item_id", "language"])
```

## Results

Each metric is computed in each language, then averaged over the 85 languages. Unparsed is the share of
outputs with no `yes` or `no`. In bold, the run whose model and settings label the corpus (LFM2.5). The
corpus's second labeller, Gemma 4 E4B, labels with thinking and sampling. Its row here is greedy decoding
without thinking ([#514](https://github.com/NoeFlandre/PAMPA/issues/514)).

{results_table}

*Table: every run, highest balanced accuracy first.*

![Balanced accuracy against model size](plots/pareto.png)

*Figure: balanced accuracy against total parameters. A runtime variant repeats its model and has no point.*

## The gold set

The English set started from a complete human reference. An independent model assessment flagged 42
disagreements, which a human reviewed again. Sixteen labels changed (13 `no` to `yes`, 3 `yes` to `no`),
giving 160 `yes` and 140 `no`. The 300 sentences are 100 each from OSM descriptions, websites and Wikipedia.
Only `sentence` was translated, by gpt-5.6-luna at max reasoning through the Codex harness. Every
translation keeps the English label and metadata, in the same row order. The non-English items are machine
translations, not native text. A map of the 300 places is at
[tag v5.2](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/blob/v5.2/benchmarks/relevance/reports/v3-world-distribution.png).

## Method

### Generative models

Every generative model reads the same English prompt, with greedy decoding, seed 0, `max_new_tokens=4096`
and `bfloat16`. The batch size depends on the model. The verdict is the last standalone `yes` or `no` in the
output. An output without one counts as unparsed. `unsloth/Qwen3.8-27B-GGUF@UD-IQ2_XXS` runs the `UD-IQ2_XXS`
GGUF quant through llama.cpp with the same prompt, template, decoding and budget. Replace `{{}}` with the
sentence:

```text
Classify whether the TARGET SENTENCE contains information about the target place that could help characterize its land use, land cover, or geographic environment from remote sensing, either directly or through observable proxies.

Return exactly one token: yes or no.

Answer yes for information about vegetation, agriculture, forests, water, soil or surface, terrain, buildings, settlements, infrastructure, transport networks, mining, managed land, or other human or natural features with a spatial or remotely detectable signature.

Answer no for information only about history, administration, people, events, demographics, economy, navigation, or activities with no meaningful land-use, land-cover, or remotely detectable implication.

Output only the lowercase token yes or no.

TARGET SENTENCE: {{}}
```

### Scoring models

A scoring model gives each item a score from 0 to 1, and one fixed rule turns it into a verdict. No
threshold was tuned for the results above. Every scoring run uses batch 16 and seed 0, in `bfloat16` except
`fastino/gliner2.5-multi-v1` (`float32`) and `convaiinnovations/laya-multilingual` (its dtype varies and is in
each row of `scores.parquet`).

| Model | Input | Score and rule | Sequence length (tokens) | Revision |
|---|---|---|---|---|
| Alibaba-NLP/gte-multilingual-reranker-base | sequence classifier: prompt and sentence pair | sigmoid relevance logit, yes if score ≥ 0.5 | 8192 | 8215cf04918ba6f7b6a62bb44238ce2953d8831c |
| BalaRajesh1/mmbert-small-nli | NLI zero-shot pipeline: sentence premise and hypothesis | entailment probability, yes if score ≥ 0.5 | 512 | 2e7a7a1b86760ec00c5596f86e5b8bcb9ff8d9fb |
| LiquidAI/LFM2.5-2.6B@logprob | causal LM, no decoding: the generative prompt and chat turn, empty think block | first-token P(yes) against P(no), the larger wins | 8192 | 654f9463ce32b05d0429d76fe1f580b27d4c1ac0 |
| MoritzLaurer/bge-m3-zeroshot-v2.0 | NLI zero-shot pipeline: sentence premise and hypothesis | entailment probability, yes if score ≥ 0.5 | 512 | 9abf1c8aaeb82a2447809c20753ed0b106b76652 |
| MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 | NLI zero-shot pipeline: sentence premise and hypothesis | entailment probability, yes if score ≥ 0.5 | 512 | b5113eb38ab63efdd7f280f8c144ea8b13f978ce |
| Qwen/Qwen3-Reranker-0.6B | causal-LM reranker: manual yes/no reranker turn | yes/no next-token probability, the larger wins | model-defined | e61197ed45024b0ed8a2d74b80b4d909f1255473 |
| Qwen/Qwen3-Reranker-4B | causal-LM reranker: manual yes/no reranker turn | yes/no next-token probability, the larger wins | model-defined | 22e683669bc0f0bd69640a1354a6d0aebcfeede5 |
| convaiinnovations/laya-multilingual | typed decision model: JSON state and 4 `noul` questions per call | Laya `noul` yes probability, yes if score ≥ 0.5 | 1024 | b4a904d1a2a54c822b829e24291d4b8f280fe43e |
| fastino/gliner2.5-multi-v1 | GLiNER2 classify_text: sentence and hypothesis label | label confidence, yes if score ≥ 0.5 | model-defined | a221b77a8baf4a613b8f8652661d41fa10a5641e |
| knowledgator/gliclass-multilang-mini | GLiClass zero-shot: sentence and hypothesis label | label probability, yes if score ≥ 0.5 | 512 | 0bd888b6c3ef9fca5f0a9d407bddfbbc7623486b |
| knowledgator/gliclass-multilang-ultra | GLiClass multi-label: sentence and one English hypothesis | sigmoid yes-label score, yes if score ≥ 0.5, ties yes | 512 (29–212 used) | 33c3ffec64056b0d37173d2dd90b885ac29b72c3 |
| mixedbread-ai/mxbai-rerank-base-v2 | causal-LM reranker: official query/document turn | sigmoid(1-logit - 0-logit - 4.5), yes if score ≥ 0.5 | 8192 | 3ea9d4dffa7d12a4f366be8e275c349de9fc9865 |
| LiquidAI/d1-3B | official AutoModel `system_one_batch`, one typed `noul` question per sentence | yes if P(yes) > 0.5, ties no | 32768 | 051bcc464b01b9f92942b364d9586b0ef5912432 |

The rerankers (gte, both Qwen3 rerankers, Laya, mxbai) read this input, with the sentence in place of `{{}}`:

```text
<Instruct>: Judge whether the Document carries information about its target place that could help characterize land use, land cover, or the geographic environment from remote sensing, either directly or through observable proxies. Answer yes for vegetation, agriculture, forests, water, soil or surface, terrain, buildings, settlements, infrastructure, transport networks, mining, managed land, or other human or natural features with a spatial or remotely detectable signature. Answer no for information only about history, administration, people, events, demographics, economy, navigation, or activities with no meaningful land-use, land-cover, or remotely detectable implication.
<Query>: Does this sentence carry land-use, land-cover, or geographic-environment signal observable from remote sensing?
<Document>: {{}}
```

The NLI and label-matching models (mmBERT, bge-m3, mDeBERTa, GLiNER2, both GLiClass models) take the sentence
as premise and this hypothesis: "This sentence contains information useful for inferring the land use or land
cover of the associated geographic place."

The best threshold of each scoring model was picked on these same labels, so read the table below as an upper
bound, not a held-out result. ROC-AUC needs no threshold. The `thresholds` column of `runs.parquet` holds the whole
sweep. d1-3B had no sweep.

{thresholds_table}

*Table: each scoring model's best metric over its sweep, with the threshold that gives it.*

### Notes on single runs

- **LiquidAI/d1-3B** uses its official interface, with the rubric as one typed `noul` question per sentence.
  It runs all 85 languages, although its model card lists 16. Its 861 items with the published score
  `0.500000` are all `no`. The full-precision scores were not stored, so these may be exact ties or values
  just under 0.5. Replaying the stored scores with `P(yes) > 0.5` gives back all 25,500 saved verdicts. The
  run used code commit `53608400649507118903868ec571746f91d734ea`, Transformers 5.17.0, and the gold set at
  `NoeFlandre/landuse-sentence-relevance-golden-human-set@d431a6c522b3c3a616e4f3d2814906c3011843e7` (whole-set
  SHA-256 `7ab151eb5515a46f3a1c10b4f7df06bd53166db503790747f0f753cff43ee5f0`).
- **knowledgator/gliclass-multilang-ultra** runs in GLiClass multi-label mode, with the model and tokenizer
  pinned. Its model card lists 20 training languages, so the other 65 results are cross-lingual. All 25,500
  inputs are 29 to 212 tokens long, under the 512-token cap, and no prediction is truncated. It ran on one
  NVIDIA A100-SXM4-40GB (OAR jobs 2075413 and 2075414) in about 4 minutes, with Python 3.12.14, PyTorch
  2.14.0+cu130, Transformers 5.17.0 and GLiClass 0.1.20, from code commit
  `98f9e9d230287034c4650d076e196693b26e72bd`, on the same gold set. The load log reports the T5 embedding as
  missing because it is tied to `shared.weight`, which
  [GLiClass 0.1.20 handles](https://github.com/Knowledgator/GLiClass/blob/68132def761c2dccc20d1a71c04abdc5db35463f/gliclass/model.py).
- The manifests and audits of these two runs (`liquidai-d1-3b-20261013T1022Z` and
  `gliclass-ultra-20261013-v1`), with the SHA-256 of every file they wrote, stay in
  [`reports/` at tag v5.2](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v5.2/benchmarks/relevance/reports).
- **LFM2.5-2.6B, log-probabilities against generation.** Same model, prompt and languages.

  | Method | F1 | MCC | Unparsed | ROC-AUC | GPU hours | ms per item |
  |---|---:|---:|---:|---:|---:|---:|
  | generation and parsing | 0.8029 | 0.5352 | 0.0042 | | 40.11 | 5663.1 |
  | yes/no log-probabilities | 0.6965 | 0.0191 | 0.0 | 0.7773 | 0.06 | 9.0 |

  On the same GPU (NVIDIA A100-SXM4-40GB, en, fr and zh), generation took 2462 s and log-probabilities 7.1 s
  (349x).

### Runtime

`runs.parquet` holds each run's runtime, device, batch size, wall time and throughput, over its 85 language
runs, and `scores.parquet` the same per language. Devices and runtimes differ, so compare speed only between runs with the same runtime, mode and
GPU. The GPU also changes some verdicts. On 15 overlapping languages, LFM2.5-2.6B with SGLang changed 474 of
4,500 verdicts between an A40 and an RTX 6000 Ada. LFM2.5-8B-A1B changed 31 of 300 across GPU types. VL-3B
with SGLang changed 158 of 25,500 between an RTX A6000 and an RTX 6000 Ada, and 0 of 25,500 with DSpark on the
same GPU. Throughput mode against batch size 1 changed 2 of 300 VL-3B English verdicts. Continuous batching in
Transformers fails on LFM2 with `Invalid group type: conv`.

DSpark is the speculative-decoding draft of the LFM2.5 models. With greedy decoding it should give the same
text as the SGLang run of the same model.

| Model | SGLang tokens/s | DSpark tokens/s | Speed-up | Verdicts that differ | Texts that differ |
|---|---:|---:|---:|---:|---:|
| LFM2.5-1.2B-Instruct | 436.31 | 368.66 | 0.84x | 0 | 0 |
| LFM2.5-2.6B | 745.47 | 1624.44 | 2.18x | 3004 | 24962 |
| LFM2.5-8B-A1B | 653.56 | 951.41 | 1.46x | 4641 | 25029 |
| LFM2.5-VL-3B | 175.03 | 151.9 | 0.87x | 0 | 0 |

*Table: each model over its 25,500 items in 85 languages. Only VL-3B and 1.2B match their SGLang run.*

## Provenance

The benchmark ran from `NoeFlandre/benchmark-llms-landuse-relevance` (gold set
`NoeFlandre/landuse-sentence-relevance-golden-human-set`). Its code is kept as a git bundle at Corpus tag
v4.0.2, in [`provenance/code/`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v4.0.2/provenance/code).
It is not in the PAMPA repository yet ([#515](https://github.com/NoeFlandre/PAMPA/issues/515)). Each run's
row in `runs.parquet` records its model revision, prompt SHA-256 and settings. The files were laid out
by `pampa_corpus.relevance_benchmark`, which checks that no value of the former `reports/` folder is lost
([#524](https://github.com/NoeFlandre/PAMPA/issues/524)).

## License

The sentences and their metadata come from OpenStreetMap ([ODbL 1.0](https://opendatacommons.org/licenses/odbl/)),
from Wikipedia ([CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) and from third-party
websites. The rights to website text stay with each site. The runs, predictions and results are model outputs
and metrics produced by this project.
