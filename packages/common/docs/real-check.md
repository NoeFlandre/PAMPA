# Check the real models

The tests run every job on a fake Grid'5000 with small stand-ins for the models. They cannot see that a new
version of vLLM, SGLang, CTranslate2 or CUDA changes what the real models answer. These checks can. Each makes a
small part of a published result again, compares it with what is published, and ends with status 0 when every line
says `PASS`, 1 when one says `FAIL`. A `NOTE` is told and never fails.

Run them after a library update that reaches a job image, or to try a change of the launcher or of the job
scripts with real work. None writes to a published dataset. The last step of the
[map of the raw extracts](#6-map-of-the-raw-extracts) and the [new texts](https://noeflandre.github.io/PAMPA/corpus/new-texts/#with-the-real-models) open a pull request.

## In order

Each step only starts when the ones above it passed, except that the checks of one row can run side by side.

| Step | What | Where | Disk | About |
| --- | --- | --- | --- | --- |
| 1 | [Room, token, images](#1-before-anything) | every site | none | 10 minutes |
| 2 | [Corpus: translate and embed](#2-corpus-translate-and-embed) | Nancy and Rennes | under 1 GB in the home | 2 hours |
| 3 | [Corpus: relevance labels](#3-corpus-relevance-labels) | Sophia or Nancy | under 1 GB in the home | 1 hour |
| 4 | [Photos: captions and their vectors](#4-photos-captions) | two sites or more, from Nancy | under 1 GB in the home, up to 30 GB on the node | 2 hours |
| 5 | [Assessment: a short run](#5-assessment-a-short-run) | all four sites | 18 GB in each home, deleted after | 2 hours |
| 6 | [Map of the raw extracts](#6-map-of-the-raw-extracts) | Nancy, CPU | 1.1 GB in the home | 4 hours |
| 7 | [Published vectors, Photos Explorer](#7-published-vectors-and-the-photos-explorer) | Grenoble, CPU | up to 110 GB in `/tmp` | 3 hours |
| 8 | [The whole Corpus rebuilt](#8-the-whole-corpus-rebuilt) | Nancy or Rennes, CPU | 150 GB in `/tmp` | 12 hours |
| 9 | [Corpus: new texts, on a page of its own](https://noeflandre.github.io/PAMPA/corpus/new-texts/#with-the-real-models) | Nancy | 160 GB in `/tmp` | 4 hours |

The times are walltimes to ask for, not measures. Steps 6 to 8 use no GPU and can start at the same time as step 2.

## 1. Before anything

Check main out on the sites, as each step says, and use the same commit for all of them. Its images exist once the Image
workflow of that commit is green. The two images of the caption jobs (`gemma` and `lfm`) are not published at each merge: run the workflow
on main by hand before step 4 ("Run workflow"). For another branch, run it on that branch first. All job lines
use these two shell functions, on the frontend of the site. `GPUS` names clusters of the site with 24 GB of GPU
memory or more: `'granite', 'gres', 'gruss', 'grat'` at Nancy, `'abacus25', 'abacus28', 'abacus30'` at
Rennes, `'musa'` at Sophia, `'vercors16', 'vercors17'` at Grenoble.

```bash
GPUS="'granite', 'gres', 'gruss', 'grat'"
SAFE="cluster NOT IN ('mercantour1', 'mercantour2', 'roazhon11', 'roazhon12')"  # their CPUs are too old
cpu() { oarsub -q abaca -p "gpu_count=0 AND $SAFE" -l "host=1,walltime=$1" -O 'real-check-%jobid%.out' -E 'real-check-%jobid%.err' "$2"; }
gpu() { oarsub -q abaca -p "cluster IN ($GPUS)" -l "gpu=1,walltime=$1" -O 'real-check-%jobid%.out' -E 'real-check-%jobid%.err' "$2"; }
```

Then look at the four sites, from the frontend of Nancy, once `~/pampa-repo` is there (step 2 clones it):

```bash
PYTHONPATH=pampa-repo/packages/common/src python3 -m pampa_common.dispatch.look
```

It only reads. For each site it prints `quota -w` and the largest folders as they are, then one line per mark.

**Pass:** status 0. Every home has 19 GB free (24.4 GB is the limit, and step 5 needs 18), its token works and only
its owner can read it, and no job is left. Then compare the free space with `quota -w` by eye: the launcher relies on
it, and the format was only known from the manual before the first run. Never start a step on a site with less room
than its row says. A folder of an earlier run that fills a home is deleted only by its owner.

## 2. Corpus: translate and embed

2,000 published sentences are translated again and 2,000 texts embedded again, by the jobs of a release, in the two
private buckets of these jobs. On each site, from a computer: `ssh <site> 'bash -s' < scripts/g5k/site_setup.sh` in
`packages/corpus` (`BRANCH=<branch>` in front of `bash` for another branch than main). Then:

```bash
cpu 1:00 "bash ~/pampa-src/scripts/g5k/convert_model.sh"                     # once: the model goes to the bucket
cpu 1:00 "bash ~/pampa-src/scripts/g5k/gpu_check_job.sh plan --revision v5.4"
gpu 1:00 "bash ~/pampa-src/scripts/g5k/translate_job.sh"                     # on both sites
gpu 1:00 "bash ~/pampa-src/scripts/g5k/embed_job.sh"                         # on both sites
cpu 1:00 "bash ~/pampa-src/scripts/g5k/gpu_check_job.sh report"
cpu 1:00 "bash ~/pampa-src/scripts/g5k/gpu_check_job.sh clear"               # once the report is kept
```

**Pass:** every sentence and text came back, at least 95% of the translations and of their flags are the published ones,
and the vectors have a cosine of at least 0.99 with the published ones, 0.999 on average.
`plan` refuses to start when a bucket still holds the work of a release.

**With the launcher.** Add `--broken` to `plan`: one more shard, that no job can do. Then replace the two `gpu`
lines by the launcher, on the frontend of Nancy, with `translate.toml` and then `embed.toml`:

```bash
bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh start ~/pampa-src/configs/translate.toml
```

While the first one runs, `oardel` the running `translate.launcher` job once, not the waiting one.

**Pass:** the waiting launcher takes over within minutes, jobs ran on two sites or more, `report` passes, and the last
`translate.launcher` ends with status 4 after the line `given up, tried again by the next start: check/broken`. The
launcher of `embed.toml` ends with status 0.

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

Published shards are captioned again by each captioner, and one published file of 18,987 LFM captions is embedded
again, all by the launcher as a [trial](https://noeflandre.github.io/PAMPA/photos/grid5000/): nothing goes to the
Hub. Check the code out on every site as that page says. Then on the frontend of Nancy, one model after the other,
each once the run before has ended:

```bash
MODEL=lfm ITEMS="wikimedia/shard-0000{0..7}.parquet wikimedia/no-such-shard.parquet"   # then
# MODEL=gemma ITEMS=wikimedia/shard-00000.parquet
# MODEL=lfm-embed ITEMS=wikimedia/shards-00000-00065.parquet
mkdir -p pampa-work
eval echo "$MODEL $ITEMS" > pampa-work/TRIAL
bash pampa/scripts/g5k/dispatch.sh start
```

During the `lfm` run, `oardel` the running `pampa-photos.launcher` job once. Then compare each file, except the one
that does not exist:

```bash
ITEM=wikimedia/shard-00000.parquet
cpu 0:30 "bash pampa/scripts/g5k/cpu_job.sh caption-check $ITEM --folder ~/pampa-work/trial/$MODEL --model $MODEL --revision v4.1.3"
```

**Pass, the captions:** every photo has a caption made with the published model, prompt and seed, 95% of them end by
themselves, and their mean length is within 10% of the published one. How many captions are identical is a `NOTE`:
they are drawn at random, and another batch or GPU moves the last digits. The vectors have the pass marks of step 2.

**Pass, the launcher:** the waiting launcher took over, workers ran on two sites or more, the `lfm` run gave
`no-such-shard` up and ended with status 4, the two others ended with status 0, and the dataset has no new pull
request.

Write down the time a worker takes to pull its image and to download its model, from its log. After the last run,
delete `pampa-work/TRIAL` and `pampa-work/trial`: while the file is there, every start is a trial.

## 5. Assessment: a short run

The first 1,000 sentences of a published pool are answered again, with the launcher and the workers of a full run.
One item of 250 sentences is broken first, to see the launcher give it up. The folder `gr-eval-check` holds a `HOLD`
file, so nothing is published. From a computer: `scripts/g5k/deploy.sh <login>` in `packages/assessment`.
Then on Nancy, each line once the one before has ended:

```bash
POOL=eunis/sentences/yes/lfm25
PREPARE="GR_ROOT=gr-eval-check POOL=$POOL bash ~/gr-eval/code/scripts/g5k/prepare.sh llm"
START="GR_ROOT=gr-eval-check bash $HOME/gr-eval/code/scripts/g5k/dispatch.sh start"
cpu 4:00 "BROKEN=1 $PREPARE"     # the model goes to every home
bash -c "$START"                 # ends with status 4
cpu 1:00 "$PREPARE"              # repairs the item on every site
bash -c "$START"                 # ends with status 0
cpu 0:30 "GR_ROOT=gr-eval-check bash ~/gr-eval/code/scripts/g5k/run.sh answers-check --pool $POOL"
```

During the first start, `oardel` the running launcher once.

**Pass:** the first start gives `item-00003.parquet` up and scores nothing, the second one ends the run
(`gr-eval-check/COLLECTED`), workers ran on two sites or more, every sentence is answered, and at least 95% have the
published classes. Then delete `gr-eval-check` and `gr-eval/model` on the four sites: the model fills 18 GB of each
home.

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
cpu 6:00 "bash ~/pampa-src/scripts/g5k/crosscheck_job.sh v5.4"                                       # 110 GB in /tmp
cpu 6:00 "bash pampa/scripts/g5k/cpu_job.sh crosscheck --revision v4.1.3 --embeddings"             # 55 GB in /tmp
cpu 4:00 "bash pampa/scripts/g5k/cpu_job.sh explorer all --revision v4.1.3 --workers 16 --no-publish"
```

**Pass:** both cross-checks find no problem with the vectors, and the Explorer build ends with status 0. A cross-check
also tells the problems of the other tables: compare them with the ones already known for that version. The vectors of
Corpus v5.4 follow an older rule: its cross-check must tell 6,821,761 relevant texts without a vector, and no other problem
with the vectors ([#745](https://github.com/NoeFlandre/PAMPA/issues/745)).

## 8. The whole Corpus rebuilt

The polygons and the places of every sentence are made again from the 386 raw extracts, and compared with the
published ones. It is the only run on every extract, Italy included, the largest:

```bash
cpu 12:00 "bash ~/pampa-src/scripts/g5k/rebuild_check_job.sh v5.4"
```

**Pass:** `3 held, 0 failed`. One number is not confirmed: up to 80 texts may keep their published polygons, a count that
comes from v5.0. Any other line is a failure. The job ends by telling the memory and the disk it took: the aim is a computer with 16 GB.

## After

Delete what the checks left on the sites and look at `quota -w` again: each home is back to what step 1 showed. Keep the
`PASS`, `NOTE` and `FAIL` lines, the clusters and the image tags in the issue that asked for the check.
A pass mark that is wrong is changed in the code, with the numbers seen, never skipped.
