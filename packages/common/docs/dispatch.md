# Grid'5000 launcher

`pampa_common.dispatch` keeps GPU jobs going on [Grid'5000](https://www.grid5000.fr) until a project has nothing
left to do, within the [usage policy](https://www.grid5000.fr/w/Grid5000:UsagePolicy). The Corpus, Photos and
Assessment jobs all run through it. It uses the standard library only, so any node can run it as it is.

## What it does

A launcher is a small CPU job. Every few minutes it asks each site about its jobs, decides what is missing, and
submits it. It makes the same promises to every project:

* **It survives its own death.** Each launcher job queues the next one before it does anything else. The next one
  starts when the first ends, for whatever reason, and finds the running jobs again by their names.
* **There is one at a time.** Starting a launcher twice does nothing, and a second one leaves at once.
* **A silent site is left alone.** Its jobs are neither lost nor judged, and the other sites go on.
* **A cluster that fails twice in a row** (OAR refuses the job, or the job dies without doing anything) is left
  alone for two hours, then tried again.
* **A home is never filled.** Each cycle reads the storage quota of every site. A site with less than 1 GB left under
  its soft limit gets no new job and no new work, and the other sites take over what it had not started. Its running
  jobs finish. It is used again as soon as there is room.
* **A launcher that cannot work stops.** After five failures in a row no other is queued.
* **The policy holds.** No job in the default queue crosses 09:00 or 19:00 Paris time. By day, those clusters are
  used through the besteffort queue or not at all.

## The two kinds of plan

| | `free`: fill the GPUs that are free now | `feed`: feed a folder of work on each site |
|---|---|---|
| Used by | Corpus | Photos, Assessment |
| Jobs | one hour each, on GPUs that are free at this moment | workers of a few hours, which may wait in a queue |
| Work | the project's own command says how much is left | the launcher puts items in the site's `queue/` folder, and each worker claims one at a time |
| Results | the jobs bring them home themselves | the launcher collects them from the site's `outbox/` folder |
| Settings | a TOML file | Python, in the project |

They share everything else: `launcher` (the cycle), `relay` (the chain of launcher jobs), `grid` (ssh, OAR, rsync),
`policy`, `health` (what failed and until when), `state` (what is remembered between two launchers) and `status`
(the progress report).

`worksite` is the folder of work: an item moves from `queue/` to `claimed/<job id>/` to `outbox/` by renames, so two
workers never take the same one, and the items of a dead worker go back to the queue. A worker imports it to
claim and finish its items.

## A project in a TOML file

A project describes its GPU pools and commands in a TOML file, for example
[`packages/corpus/configs/translate.toml`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus/configs):

```toml
name = "my-project"                       # the jobs are named my-project.<cluster>
logs = "pampa-logs/my-project"            # the GPU jobs' logs, <job id>.{out,err}, from the home folder
pending = "bash $HOME/my-project/pending.sh"  # runs where the launcher runs and prints the work items
job = "bash $HOME/my-project/job.sh"      # run on the GPU node
ready = "test -d $HOME/my-project"        # passes on a site's frontend once the site can run the job

[limits]
per_site = 24
total = 60
besteffort = 4
per_item = 60
items_per_job = 1

[[sites]]
site = "nancy"
cluster = "gres"
gpu_model = "L40S"
memory_gb = 48

[[sites]]
site = "rennes"
cluster = "abacus27"
gpu_model = "H100 NVL"
memory_gb = 96
queue = "besteffort"   # bf16 = false for GPUs without bfloat16
```

The `pending` command prints the work items as JSON, in priority order:

```json
[{"key": "translate", "memory_gb": 16, "remaining": 412, "done": 88, "fp16_ok": true}]
```

Every job gets `DTYPE`, which is `float16` on GPUs without bfloat16. The limits count every job of the user, those
submitted by hand included, and launchers excepted. A job that still waits after 9 minutes is cancelled. An item
whose jobs end three times in a row without progress is given up.

## Running it

On Grid'5000, from a frontend, for a project in a TOML file:

```bash
bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh start ~/pampa-src/configs/translate.toml
```

Its logs are in `~/pampa-logs/dispatch`. Photos and Assessment have their own scripts (see their documentation).
To see what a launcher would submit, without submitting anything:

```bash
python -m pampa_common.dispatch CONFIG --dry-run
```

To stop a launcher, delete its jobs with `oardel`, the waiting one first.

## Where it comes from

The Corpus launcher was its own repository, `g5k-dispatch`, until December 2026. Its history is in the git history
of this repository and, at Corpus tag v4.0.2, in
[`provenance/code/g5k-dispatch.bundle`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v4.0.2/provenance/code).
