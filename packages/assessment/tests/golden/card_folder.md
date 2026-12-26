# EUNIS habitats from land-use sentences, labelled by Gemma 4 E4B-it

This folder scores 100,000 English sentences of the [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) that Gemma 4 E4B-it labelled as describing land use. A sentence's true classes are the [EUNIS habitat map](https://zenodo.org/records/16985100) classes that cover at least 10% of its polygon. The [dataset card](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment) explains the method and compares every pool.

## Results

Level-1 F1 on the 18,530 sentences of the held-out regions, from 0 to 1, higher is better. Brackets give the 95% bootstrap interval.

| Method | Micro F1 | Macro F1 |
|---|---|---|
| Majority class (`URBAN`) | 0.282 [0.272, 0.292] | 0.038 [0.028, 0.048] |
| Nearest neighbours by location only | 0.314 | 0.185 |
| Nearest neighbours by text, k = 25 | 0.364 [0.354, 0.374] | 0.186 [0.176, 0.196] |
| Language model, zero-shot | 0.333 [0.323, 0.343] | 0.204 [0.194, 0.214] |

The language model scores above the majority class on macro F1 (0.204 against 0.038). Nearest neighbours by text score above location only on micro F1 (0.364 against 0.314).

Against the sentences not labelled as describing land use, on the H3 cells both groups share and at one class mix, the language model scores 0.360 micro F1 on 97,060 sentences. The majority class scores 0.347.

## Files

| File or folder | What it holds |
|---|---|
| `summary.json` | The pool's record, with its texts, labeller or captioner, sizes and source revision. |
| `llm/` | The language model's answer to every text, and its scores. |
| `knn/` | Nearest neighbours by text embedding, with the test regions and the scores. |
| `location/` | Nearest neighbours by location only, and their gap to the text. |
| `analyses/balanced/` | Scores against the paired group, on shared cells at one class mix. |
| `assets/` | Maps of the sample and of the test regions. |
