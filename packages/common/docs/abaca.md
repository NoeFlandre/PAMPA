# Grid'5000 jobs

How the PAMPA jobs run on Grid'5000's abaca GPU queue: the container images they run from, and the queue,
site and quota facts behind the job scripts. Each package's docs link to this one page. GPU jobs are placed
by the [launcher](https://noeflandre.github.io/PAMPA/common/dispatch/) (`pampa_common.dispatch`).

## Container images

Jobs do not build environments: each repo's job scripts run its commands from the container image that
its CI builds from the repo's `Dockerfile` and pushes to the Hugging Face registry on every merge to
main that changes the package or `packages/common`, tagged with the commit SHA. `scripts/g5k/image.sh`, a shell helper kept once in `packages/common/shared/` and linked from each package, does the
rest in the job:

- **Pin:** it finds the tag of the commit checked out on the frontend (`IMAGE_FLAVOUR`, when set,
  prefixes it, as `label-<sha>`; in a repository with several packages, `IMAGE_PATHS` makes it the last
  commit that touched the package, which is the one CI tags) and resolves it to its digest, so a job runs the code it was
  submitted with, and the digest goes to the job as `PAMPA_IMAGE`. The dataset cards print it
  next to the code link.
- **Pull once per node:** Apptainer pulls the image into `/tmp/pampa-images`, never the home.
  Jobs on the same node wait for one pull and share it; an image unused for a day is deleted.
- **Check the CPU:** the images' Polars needs AVX2, so a job stops at once (exit 7) on a node without
  it: abaca's `mercantour1` and `mercantour2` at Sophia (Ivy Bridge) and `roazhon11` and `roazhon12` at Rennes
  (Sandy Bridge). CPU jobs at those sites add
  `AND cluster NOT IN ('mercantour1', 'mercantour2', 'roazhon11', 'roazhon12')` to their `-p`.
- **Run:** `in_image CMD` runs a command in the image with the GPU (`--nv`) when the node has one,
  the home and `/tmp` mounted as they are outside, and the site's ssh configuration.

| Repo | Image | Flavours |
| --- | --- | --- |
| PAMPA-Corpus | [`cr.hf.co/noeflandre/pampa-corpus`](https://huggingface.co/containers/NoeFlandre/pampa-corpus) | `<sha>` (translate, embed, split, tokenize, explorer), `label-<sha>` (SGLang on the CUDA toolkit), `vllm-<sha>` (vLLM on the same toolkit, for the translation benchmark) |
| PAMPA-Assessment | [`cr.hf.co/noeflandre/pampa-assessment`](https://huggingface.co/containers/NoeFlandre/pampa-assessment) | `<sha>` (vLLM, labelling) |
| PAMPA-Photos | [`cr.hf.co/noeflandre/pampa-photos`](https://huggingface.co/containers/NoeFlandre/pampa-photos) | `<sha>` (SigLIP2 on CPU torch, maps, card, explorer), `gemma-<sha>` and `lfm-<sha>` (vLLM, the caption workers) |

Each image is tagged `<sha>`, the last commit that touched its package or `packages/common`. A release
(Release workflow) also tags the images of its commit with its own tag, such as `corpus-v3.1.0`,
`label-corpus-v3.1.0` and `vllm-corpus-v3.1.0`, so a release names the exact images that ran it. Anyone can pull them without a token.

Main does not publish the images with `only_by_hand` in `.github/images.json` (`gemma` and `lfm`, until they are tested
on a real GPU). To have those of a commit, use "Run workflow" on the Image workflow.

The images hold no model weights: those stay on the Hub at pinned revisions. The jobs pull with the Hub token, so
they count against the account's rate limits rather than the site's address.

No script names a machine path. Each place comes from an environment variable with a default:

| Variable | Default | What |
| --- | --- | --- |
| `HF_TOKEN` | read from `HF_TOKEN_PATH` | the Hub token the jobs use (`hub_token` in `image.sh`) |
| `HF_TOKEN_PATH` | `~/.hf_token`, else `~/.cache/huggingface/token` | the file that holds it, mode 600 |

Each repo's own variables (its code and work folders on the frontend) are listed in its docs.
To run a branch before merging it, run the repo's Image workflow on that branch ("Run workflow"),
then check the branch out on the frontend.

## Policy and sites (audited 2026-12-03)

Queue and policy facts, checked live with `oarstat`, `oarnodes` and `usagepolicycheck`:

- Abaca GPU nodes accept walltimes of 24 h, 48 h or 7 days, depending on the node.
- `usagepolicycheck` shows no daytime quota for the abaca clusters. Clusters that have one
  (for example `grouille`) count a job that crosses 09:00 or 19:00 for its full length.
- Fair share is OAR's `Karma`, shown in `oarstat -f`.

| Site | Abaca GPU clusters | Free GPUs, 3 Dec 10:45 UTC |
| --- | --- | --- |
| Nancy | granite, grele, gruss, grue, graffiti, grat, gratouille, gres | 21 |
| Rennes | abacus1, 2, 4, 8, 9, 11, 14, 16, 25, 28, 30 | 8 (abacus30) |
| Sophia | musa, esterel10, 19, 20, 27, 28, 29, 41 | 0 |
| Grenoble | vercors16, vercors17 | 0 |

Lille, Lyon, Nantes, Toulouse and Luxembourg have no abaca GPUs.

Per-user home quotas were over the soft limit on Nancy (76.6 GB against 24.4 GB, 97.7 GB
hard), Grenoble and Rennes, with a 6-day grace. Sophia was just under. Keep inputs and
outputs out of home where possible: stage in `/tmp` and gather into one site.

## Storage and quota

Every site gives this user a home quota with a 24.4 GB soft limit and a 97.7 GB hard
limit. Going over the soft limit starts a 6-day grace, after which writes stop. Usage
on 2026-12-03 (`quota -s`):

| Site | Home used | Status |
| --- | --- | --- |
| Nancy | 83.3 GB | over soft, grace running |
| Rennes | 25.3 GB | over soft, grace running |
| Grenoble | 24.7 GB | over soft, grace running |
| Sophia | 23.5 GB | just under soft |
| Lille, Lyon, Nantes, Toulouse, Luxembourg | under 0.1 GB | room to spare |
