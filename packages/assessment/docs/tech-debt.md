# Tech debt

Known weaknesses, why each exists and how it goes away. Remove an entry in the pull request that fixes it.

| Weakness | Cause | Cleanup |
| --- | --- | --- |
| Most command handlers in `cli/` are marked `pragma: no cover`. | They wire Hub downloads, Grid'5000 jobs and GPU engines together, which unit tests cannot run. | Keep handlers thin: they parse options and call tested functions. Test the command line itself (options, help, exit codes) with a runner. |
| The work queue is a tree of folders on each site's home, claimed by atomic rename. | It needs nothing but a shared file system, which every site has. | Accept: it works and is tested. Revisit only if a site loses its shared home. |
| The published nearest-neighbour runs cannot be redone exactly. | They embedded their texts again and kept no vector. | Keep the vectors of the next GPU run, then search them on the processor (`--device cpu`), which takes 15 s. |
| vLLM, the embedder and the GPU search (`engine.py`, `embedding.py`, `search.py`) are exercised on Grid'5000, not in CI. | They need a GPU. | The complexity cap (5) keeps their CRAP score under 6; the `check.sh` job runs on Grid'5000. |
