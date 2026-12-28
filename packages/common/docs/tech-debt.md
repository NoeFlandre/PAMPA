# Known weaknesses

Why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Where | Weakness | Cause | Cleanup |
| --- | --- | --- | --- |
| All | The GPU code runs in CI on tiny models only ([engines](https://github.com/NoeFlandre/PAMPA/tree/main/engines)). SGLang does not even start there. | They need a GPU and the real models. | A short real job on Grid'5000 before a long run. The limit on complexity keeps the CRAP score of this code under 6. |
| Corpus, Photos | The explorer Spaces have their own environment on Python 3.12. | The Spaces Gradio runtime pins its Python. | Use the package's Python when the runtime offers 3.13. `make space` runs the same checks on them. |
| Photos | `fetch` stops when a photo of its batch has a license that does not allow sharing it. | The check on public tables refuses such an image, and only `private` moves images, from photos already on the Hub. | Once new photos are needed, store the image in the private dataset and the row without it in the public one. |
| Assessment | The published nearest-neighbour runs cannot be redone exactly. | They embedded their texts again and kept no vector. | Keep the vectors of the next GPU run, then search them with `--device cpu`. |
