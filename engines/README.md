# The GPU code, without a GPU

The jobs that caption, embed, translate and label run on GPUs, with models of several gigabytes. These checks run
the same code on a normal processor, with tiny models: the same architectures, random weights. A pull request runs
those whose code (`environments.json`), tests or locked libraries it changes. `main` runs them all after each merge.

They show that the code runs in the locked versions, and that the libraries still do what it expects. They
say nothing about the quality of the results.

```bash
make engines                          # every environment, from the root of the repository
make engines ENGINES="corpus-jobs"    # one of them
```

It needs Linux on x86-64, `uv` and `jq`. Each environment takes 2 to 5 GB in `engines/.venv-*`.

## What runs

| Environment | Code | Checked |
|---|---|---|
| `photos-gemma` | Photo captions with Gemma 4 on vLLM | One row per photo, the same caption for the same seed, photos within the visual budget |
| `photos-lfm` | Photo captions with LFM3-VL on vLLM | The same |
| `photos-embed` | SigLIP photo vectors, landscape prompts, Harrier caption vectors | Shapes, unit length, Harrier's vectors equal those computed one text at a time |
| `corpus-jobs` | Harrier sentence vectors, NLLB translation, GlotLID, prompt tokens | Harrier as above, token budgets, languages, the chat template's exact tokens |
| `corpus-vllm` | The translation benchmark on vLLM | Every segment gets a translation and its run columns, within its budget |
| `corpus-label` | Land-use labels with SGLang | Only what does not need the engine, see below |
| `assessment` | Qwen3.5 answers and Harrier vectors on vLLM, nearest neighbours | Order, repeatability, Harrier as above, exact neighbours |

`environments.json` lists them. `check.sh` builds one from the job's own `uv.lock` and runs its tests.
`tiny_models.py` makes the models.

## What still needs a GPU

- **SGLang** refuses to start without one. Its checks cover the settings the labelling gives it, and the errors
  it reads back. One test expects the refusal, so it fails on the day SGLang accepts a processor.
- **MetricX and COMET** (`packages/corpus/scripts/translation_metrics.py`) ask for a GPU by name and have their
  own lock. They are not checked here.
- **The builds differ.** PyTorch, vLLM and Triton have the locked version, in their build for processors. An error
  in a CUDA library, or in half precision on a GPU, does not show here.
- **Three vLLM settings differ** (`conftest.py`): no warm-up, float32 (the evaluation's checks keep the jobs'
  bfloat16), and top-k and top-p in PyTorch (`processor_worker.py`). The rest is what the jobs give.
- **Triton is corrected** (`processor_worker.py`). Its build for processors goes by the processor's model, and uses
  AVX-512 even where GitHub's machine hides it. It is told which instructions the machine has.
