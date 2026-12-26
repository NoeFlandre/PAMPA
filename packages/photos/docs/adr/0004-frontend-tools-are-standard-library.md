# 0004. Frontend tools use the standard library only

Status: Accepted (2026-12-08, launcher moved to `pampa_common` 2026-12-27)

## Context

The job scripts and the person watching the captions use the Grid'5000 frontends, which have the system
Python and no project environment. Everything else runs as a `python -m pampa_photos` command inside a job.

## Decision

- `g5k.models` (the captioner settings) and `pampa_common.dispatch` (the launcher's job chain, the site work
  folder and the progress report) import the standard library only, with their package's own small modules. They
  run as `PYTHONPATH=<package>/src python3 -m <module>`.
- They stay out of the main command line, which needs third-party packages.
- An import contract keeps third-party packages out of `g5k.models` and what it imports. The tests of
  `pampa_common` run its launcher with the system Python.

## Consequences

- Job scripts and the progress report work on any frontend with no install.
- There are two entry styles: the command line in jobs, and these modules on frontends. Each module's docstring
  gives its usage.
