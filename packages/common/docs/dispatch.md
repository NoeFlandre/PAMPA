# GPU dispatcher

`pampa_common.dispatch` keeps one-hour GPU jobs running on free [Grid'5000](https://www.grid5000.fr) GPUs
until a project reports that nothing is pending, within the
[usage policy](https://www.grid5000.fr/w/Grid5000:UsagePolicy). The Corpus translation and English-embedding
jobs run through it. Until December 2026 it was its own repository, `g5k-dispatch` (its history is in the git
history of this repository and, at Corpus tag v4.0.2, in
[`provenance/code/g5k-dispatch.bundle`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v4.0.2/provenance/code)).
Stdlib only.

* Default-queue jobs last one hour, are submitted only onto GPUs that are free now, and never cross 09:00 or
  19:00 Paris time, so they are exempt from the daytime quota. Between those boundaries only besteffort pools
  are used.
* Jobs are capped per site, in total and in the besteffort queue, counting **every** job of the user, so
  several dispatchers (or jobs submitted by hand) share the caps.
* Jobs still waiting after 9 minutes are cancelled; clusters that refuse submissions twice are left alone; a
  work item whose jobs end three times without progress is given up.

## Configuration

A project describes its GPU pools and commands in a TOML file, for example
[`packages/corpus/configs/translate.toml`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus/configs):

```toml
name = "my-project"                       # the OAR job name; GPU job logs in $HOME/jobs/<name>.<id>.{out,err}
pending = "bash $HOME/my-project/pending.sh"  # run where the dispatcher runs; prints the work items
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
[{"key": "translate", "memory_gb": 16, "remaining": 412, "fp16_ok": true}]
```

`exclusive: true` starts a new batch only once none of the item's jobs runs (each job then gets its own
`SHARD_INDEX` of `SHARD_COUNT`); `env` adds variables to its jobs; `done`, when given, counts the units
finished so far. Every job also gets `WORK_KEY` and `DTYPE` (`float16` on GPUs without bfloat16).

## Running it

```bash
python -m pampa_common.dispatch run CONFIG --dry-run   # one cycle, print the placements only
python -m pampa_common.dispatch run CONFIG             # a cycle every 5 minutes until done
```

On Grid'5000, `scripts/dispatch_job.sh CONFIG` runs the dispatcher inside a one-hour CPU job and resubmits
itself until the project is done, so nothing runs on a frontend or on your own machine:

```bash
oarsub -q abaca -p 'gpu_count=0' -l nodes=1,walltime=1:00 \
  "bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh ~/pampa-src/configs/translate.toml"
```
