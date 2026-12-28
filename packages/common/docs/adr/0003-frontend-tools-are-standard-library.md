# 0003. What runs on a frontend uses the standard library only

Status: Accepted (2026-12-08), moved here with the launcher (2026-12-27)

## Context

The launcher and the person who follows a run use the Grid'5000 frontends. These have the system Python, with no
project environment and no container runtime. Everything else is a command of a package, inside its image.

## Decision

- `pampa_common.dispatch` (the launcher, the site's folder of work, the progress report) and
  `pampa_photos.g5k.models` (the captioner settings) import the standard library only. An import
  contract of Photos and the tests of `pampa_common`, which run the launcher with the system Python, check it.
- They run as `PYTHONPATH=<package>/src python3 -m <module>`, and are not commands of the packages.

## Consequences

- They work on any frontend with no install, the same way for every project.
- There are two ways to start things: the command lines in jobs, and these modules on frontends.
