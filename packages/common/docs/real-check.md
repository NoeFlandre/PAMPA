# Check the real models

The tests run every job on a fake Grid'5000 with small stand-ins for the models. They cannot see that a new
version of vLLM, SGLang, CTranslate2 or CUDA changes what the real models answer. These checks can. Each makes a
small part of a published result again, compares it with what is published, and ends with status 0 when every line
says `PASS`, 1 when one says `FAIL`. A `NOTE` is told and never fails.

Run them after a library update that reaches a job image, or to try a change of the launcher or of the job
scripts with real work. None writes to a published dataset, except the last step of the
[map of the raw extracts](#6-map-of-the-raw-extracts), which opens a pull request.

## In order

Each step only starts when the ones above it passed, except that the checks of one row can run side by side.

| Step | What | Where | Disk | About |
| --- | --- | --- | --- | --- |
| 1 | [Room, token, images](#1-before-anything) | every site | none | 10 minutes |
| 2 | [Corpus: translate and embed](#2-corpus-translate-and-embed) | Nancy and Rennes | under 1 GB in the home | 2 hours |
| 3 | [Corpus: relevance labels](#3-corpus-relevance-labels) | Sophia or Nancy | under 1 GB in the home | 1 hour |
| 4 | [Photos: captions and their vectors](#4-photos-captions) | Rennes, one again on Sophia | up to 20 GB in the home per captioner, deleted after | 2 hours |
| 5 | [Assessment: a short run](#5-assessment-a-short-run) | all four sites | 18 GB in each home, deleted after | 2 hours |
| 6 | [Map of the raw extracts](#6-map-of-the-raw-extracts) | Nancy, CPU | 1.1 GB in the home | 4 hours |
| 7 | [Published vectors, Photos Explorer](#7-published-vectors-and-the-photos-explorer) | Grenoble, CPU | up to 110 GB in `/tmp` | 3 hours |
| 8 | [The whole Corpus rebuilt](#8-the-whole-corpus-rebuilt) | Nancy or Rennes, CPU | 150 GB in `/tmp` | 12 hours |

The times are walltimes to ask for, not measures. Delete the environments of step 4 before step 5 fills the
same homes. Steps 6 to 8 use no GPU and can start at the same time as step 2.

## 1. Before anything

The images of the commit must exist. For a branch, run the Image workflow on it ("Run workflow"), then check it
out on the sites as below. All job lines use these two shell functions, on the frontend of the site. `GPUS` names clusters of the site
with 24 GB of GPU memory or more: `'granite', 'gres', 'gruss', 'grat'` at Nancy, `'abacus25', 'abacus28', 'abacus30'` at
Rennes, `'musa'` at Sophia, `'vercors16', 'vercors17'` at Grenoble.

```bash
GPUS="'granite', 'gres', 'gruss', 'grat'"
SAFE="cluster NOT IN ('mercantour1', 'mercantour2', 'roazhon11', 'roazhon12')"  # their CPUs are too old
cpu() { oarsub -q abaca -p "gpu_count=0 AND $SAFE" -l "host=1,walltime=$1" -O 'real-check-%jobid%.out' -E 'real-check-%jobid%.err' "$2"; }
gpu() { oarsub -q abaca -p "cluster IN ($GPUS)" -l "gpu=1,walltime=$1" -O 'real-check-%jobid%.out' -E 'real-check-%jobid%.err' "$2"; }
```

On each site:

```bash
quota -w; du -sh ~ ~/* ~/.cache 2> /dev/null | sort -h | tail   # the home and what fills it
test -s ~/.hf_token && stat -c '%a' ~/.hf_token                 # 600
oarstat -u                                                      # no job of an earlier run
```

**Pass:** the home holds less than 6 GB (24.4 GB is the limit, and step 5 needs 18), the token is there, no job is
left. Never start a step on a site that has less room than its row says.

## 2. Corpus: translate and embed

2,000 published sentences are translated again and 2,000 texts embedded again, by the jobs of a release, in the two
private buckets of these jobs. On each site, from a computer: `BRANCH=<branch> ssh <site> 'bash -s' < scripts/g5k/site_setup.sh`
in `packages/corpus`. Then:

```bash
cpu 1:00 "bash ~/pampa-src/scripts/g5k/convert_model.sh"                     # once: the model goes to the bucket
cpu 1:00 "bash ~/pampa-src/scripts/g5k/gpu_check_job.sh plan --release v5.3"
gpu 1:00 "bash ~/pampa-src/scripts/g5k/translate_job.sh"                     # on both sites
gpu 1:00 "bash ~/pampa-src/scripts/g5k/embed_job.sh"                         # on both sites
cpu 1:00 "bash ~/pampa-src/scripts/g5k/gpu_check_job.sh report"
cpu 1:00 "bash ~/pampa-src/scripts/g5k/gpu_check_job.sh clear"               # once the report is kept
```

**Pass:** every sentence and text came back, at least 95% of the translations and of their flags are the published ones,
and the vectors have a cosine of at least 0.99 with the published ones, 0.999 on average.
`plan` refuses to start when a bucket still holds the work of a release.

## 3. Corpus: relevance labels

2,000 published sentences are labelled again with SGLang, in a bucket made for this check and deleted by the report:

```bash
export LABEL_BUCKET=<owner>/<bucket>
cpu 1:00 "LABEL_BUCKET=$LABEL_BUCKET LABEL_SAMPLE=2000 bash ~/pampa-src/scripts/g5k/label_plan_job.sh"
gpu 1:00 "LABEL_BUCKET=$LABEL_BUCKET bash ~/pampa-src/scripts/g5k/label_job.sh"
cpu 0:30 "LABEL_BUCKET=$LABEL_BUCKET LABEL_REMOVE=1 LABEL_AT_LEAST=0.98 bash ~/pampa-src/scripts/g5k/label_report_job.sh"
```

**Pass:** at least 98% of the labels are the published ones.

## 4. Photos: captions

One published shard of 313 photos is captioned again by each captioner, and one published file of 18,987 LFM captions
is embedded again. Check the code out as [Running on Grid'5000](https://noeflandre.github.io/PAMPA/photos/grid5000/)
says, then put one item in the queue of the site and start its worker. `gemma`, `lfm` and `lfm-embed` run one after the
other on a site, because they share the queue:

```bash
ITEM=wikimedia/shard-00000.parquet MODEL=gemma      # then MODEL=lfm
# ITEM=wikimedia/shards-00000-00065.parquet MODEL=lfm-embed
echo "[\"$ITEM\"]" | python3 pampa/src/pampa_photos/g5k/worksite.py pampa-work enqueue
cpu 1:00 "bash pampa/scripts/g5k/prepare.sh fingerprint $MODEL"     # its environment, and wait for it
gpu 4:00 "bash pampa/scripts/g5k/caption_worker.sh 100 $(git -C pampa rev-parse HEAD) $MODEL"
cpu 0:30 "bash pampa/scripts/g5k/cpu_job.sh caption-check $ITEM --results ~/pampa-work/outbox --model $MODEL --revision v4.1.3"
rm "pampa-work/outbox/$ITEM"                        # once the check passed, before the next model
```

**Pass:** every photo has a caption made with the published model, prompt and seed, 95% of them end by themselves, and
their mean length is within 10% of the published one. How many captions are identical is a `NOTE`: they are drawn at
random, and another batch or GPU moves the last digits. The vectors have the pass marks of step 2.

## 5. Assessment: a short run

The first 1,000 sentences of a published pool are answered again, with the controller and the workers of a full
run. The folder `gr-eval-check` holds a `HOLD` file, so nothing is published. From a computer:
`scripts/g5k/deploy.sh <login> <branch>` in `packages/assessment`. Then on Nancy:

```bash
POOL=eunis/sentences/yes/lfm25
cpu 4:00 "GR_ROOT=gr-eval-check POOL=$POOL bash ~/gr-eval/code/scripts/g5k/prepare.sh llm"   # the model goes to every home
cpu 6:00 "GR_ROOT=gr-eval-check bash ~/gr-eval/code/scripts/g5k/controller.sh"
cpu 0:30 "GR_ROOT=gr-eval-check bash ~/gr-eval/code/scripts/g5k/run.sh answers-check --pool $POOL"
```

**Pass:** every sentence is answered, and at least 95% have the published classes. Then delete `gr-eval-check` and
`gr-eval/model` on the four sites: the model fills 18 GB of each home.

## 6. Map of the raw extracts

The polygons of the 386 Geofabrik extracts are counted again, and this time the counts per cell are kept. Four jobs
count 16 shares each, one extract at a time in `/tmp`, then one job draws the map:

```bash
for FIRST in 0 16 32 48; do
  cpu 4:00 "FIRST=$FIRST WORKERS=16 SHARDS=64 bash ~/pampa-src/scripts/g5k/geofabrik_count_job.sh"
done
cpu 1:00 "bash ~/pampa-src/scripts/g5k/geofabrik_map_job.sh"
```

**Pass:** 386 files in `~/geofabrik-cells`, and exactly 846,079,346 polygons, the number of the published map. Any other
number stops the job before its pull request. A count that stopped can be submitted again: it skips what is done.
Delete `~/geofabrik-cells` once the pull request is merged, then draw the figure of the report with
`figures/preprint/extracts.py`.

## 7. Published vectors, and the Photos Explorer

These read what is published. They need no GPU and hold everything in `/tmp`:

```bash
cpu 6:00 "bash ~/pampa-src/scripts/g5k/crosscheck_job.sh v5.3"                                       # 110 GB in /tmp
cpu 6:00 "bash pampa/scripts/g5k/cpu_job.sh crosscheck --revision v4.1.3 --embeddings"             # 55 GB in /tmp
cpu 4:00 "bash pampa/scripts/g5k/cpu_job.sh explorer all --revision v4.1.3 --workers 16 --no-publish"
```

**Pass:** both cross-checks find no problem with the vectors, and the Explorer build ends with status 0. A cross-check
also tells the problems of the other tables: compare them with the ones already known for that version.

## 8. The whole Corpus rebuilt

The polygons and the places of every sentence are made again from the 386 raw extracts, and compared with the
published ones. It is the only run on every extract, Italy included, the largest:

```bash
cpu 12:00 "bash ~/pampa-src/scripts/g5k/rebuild_check_job.sh v5.3"
```

**Pass:** `3 held, 0 failed`. Two numbers are not confirmed on v5.3. Up to 80 texts may keep their published polygons, a count
that comes from v5.0. And 60 polygons are published with a wrong centre or area: until that is corrected, they may be the
only ones listed as different. Any other line is a failure. Note the memory of the job too: the aim is a computer with 16 GB.

## After

Delete what the checks left on the sites and look at `quota -w` again: each home is back to what step 1 showed. Keep the
`PASS`, `NOTE` and `FAIL` lines, the clusters and the image tags in the issue that asked for the check.
A pass mark that is wrong is changed in the code, with the numbers seen, never skipped.
