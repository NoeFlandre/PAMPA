# Grid'5000 jobs

What every PAMPA job on Grid'5000 shares: the container images it runs from, its settings, and the rules of the sites.
The [launcher](dispatch.md) places the GPU jobs. The commands of each project are in its own docs:
[Corpus](https://noeflandre.github.io/PAMPA/corpus/grid5000/),
[Photos](https://noeflandre.github.io/PAMPA/photos/grid5000/),
[Assessment](https://noeflandre.github.io/PAMPA/assessment/grid5000/).

## Container images

Jobs install nothing. CI builds an image from each package's `Dockerfile` on every merge to main that changes the package
or `packages/common`, and tags it with the commit. In the job, `scripts/g5k/image.sh` (one copy, in
`packages/common/shared/`):

- finds the tag of the commit checked out on the frontend and pins it to its digest, so a job runs the code it was
  submitted with. The dataset cards print the digest (`PAMPA_IMAGE`);
- pulls the image once per node into `/tmp/pampa-images`, never the home. An image unused for a day is deleted;
- runs the command in it (`in_image CMD`), with the GPU when the node has one, and with the home, `/tmp` and the site's
  ssh configuration.

| Image | Tags |
| --- | --- |
| [`pampa-corpus`](https://huggingface.co/containers/NoeFlandre/pampa-corpus) | `<sha>` (translate, embed, cards, explorer), `label-<sha>` (SGLang), `vllm-<sha>` (translation benchmark) |
| [`pampa-assessment`](https://huggingface.co/containers/NoeFlandre/pampa-assessment) | `<sha>` (vLLM, labelling) |
| [`pampa-photos`](https://huggingface.co/containers/NoeFlandre/pampa-photos) | `<sha>` (SigLIP2, maps, card, explorer), `gemma-<sha>` and `lfm-<sha>` (caption workers) |

They are at `cr.hf.co/noeflandre/<image>:<tag>`, and anyone can pull them without a token. `<sha>` is the last commit
that touched the package or `packages/common`. A release adds its own tag, such as `label-corpus-v3.1.0`. Model weights
are not in the images: they stay on the Hub, at pinned revisions.

- **To run a branch before merging it**, run the Image workflow on it ("Run workflow"), then check it out on the frontend.
- **Images made only by hand**: main does not publish those with `only_by_hand` in `.github/images.json` (`gemma` and
  `lfm`, until they are tested on a real GPU). Run the Image workflow for the commit you need.
- **Old processors**: Polars needs AVX2, so a job stops at once (exit 7) on `mercantour1` and `mercantour2` at Sophia, and
  on `roazhon11` and `roazhon12` at Rennes. CPU jobs there add
  `AND cluster NOT IN ('mercantour1', 'mercantour2', 'roazhon11', 'roazhon12')` to their `-p`.

## Settings

No script names a machine path. Each place comes from an environment variable with a default. Those of one project are in
its docs, and these are for all:

| Variable | Default | What |
| --- | --- | --- |
| `HF_TOKEN` | read from `HF_TOKEN_PATH` | the Hub token of the jobs |
| `HF_TOKEN_PATH` | `~/.hf_token`, else `~/.cache/huggingface/token` | the file that holds it, mode 600 |

Logs are in `~/pampa-logs/<project>/<job id>.{out,err}` on each site. `python -m pampa_common.log prune` deletes those
older than 30 days.

## Rules of the sites

- GPU jobs use the abaca queue, whose GPUs are at four sites. The table lists the clusters that were open to our
  account there in December 2026. The [others](https://www.grid5000.fr/w/Hardware) of these sites may take our jobs only
  through the besteffort queue, which the Corpus launcher also uses.

  | Site | Clusters open to us in the abaca queue |
  | --- | --- |
  | Nancy | granite, grele, gruss, grue, graffiti, grat, gratouille, gres |
  | Rennes | abacus1, 2, 4, 8, 9, 11, 14, 16, 25, 28, 30 |
  | Sophia | musa, esterel10, 19, 20, 27, 28, 29, 41 |
  | Grenoble | vercors16, vercors17 |

- Its nodes accept 24 hours, 48 hours or 7 days, depending on the node, and have no daytime quota. Clusters of the
  default queue have one, and count a job that crosses 09:00 or 19:00 for its full length. `usagepolicycheck -t` checks
  your jobs against the [usage policy](https://www.grid5000.fr/w/Grid5000:UsagePolicy).
- Nothing runs on a frontend but ssh, `oarsub` and the small programs of the launcher.
- A home holds 24.4 GB. Over that, up to 97.7 GB, writes stop after 6 days. `quota -s` shows the use. Keep inputs and
  outputs in `/tmp` and gather the results on one site.
