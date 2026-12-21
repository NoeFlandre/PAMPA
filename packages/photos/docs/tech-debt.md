# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| Command handlers (`main` of most steps) are marked `pragma: no cover`. | They wire Hub reads, writes and GPU models together, which unit tests cannot run. | Keep handlers thin: they parse options and call tested functions. Test the command line itself (options, help, exit codes) with a runner. |
| The caption workers use packed environments (`scripts/g5k/caption-env`, `lfm-env`), not the container image. | vLLM and its CUDA wheels were set up before the images existed. | Add a `caption-<sha>` image flavour, as PAMPA-Corpus does for SGLang, and delete the packed environments. |
| The vLLM caption worker, SigLIP2 and Harrier embedders run on Grid'5000, not in CI. | They need the real models and, for vLLM, a GPU. | The complexity cap (5) keeps their CRAP score under 6; pure functions around them are unit tested. |
| The explorer Space (`space/`) has its own environment on Python 3.12. | The Spaces Gradio runtime pins its Python. | Move it to the package's Python when the Space runtime offers 3.13. `make space` runs the same checks on it. |
