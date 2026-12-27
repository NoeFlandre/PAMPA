# 0004. Failed labels are repaired in their round, and say how they were reached

Status: Accepted (2026-12-09), amended by the benchmark (December 2026)

## Context

In release v3.0, 1,674,788 sentences have no LFM2.5 label and 4,652,060 have Gemma's `failed`. Nearly all of LFM2.5's
ran out of their 4,096 tokens while weighing yes against no. Gemma answered some without thinking, and the parser
read those answers as unclosed thinking.

## Decision

- The repair writes into the existing rounds: same folders, and a column `answer` that says how the label was reached
  (`reasoned` or `direct`). Its settings are in `labels/rounds.json`.
- Each way to repair is scored on the benchmark first, and used only at a balanced accuracy of 0.70 or more.
- Gemma labels every text without a decision, as its round ran (with thinking, sampled): 0.80, against 0.79 without
  thinking.
- LFM2.5's failed texts stay `failed`. Sampling again scored 0.54. Closing the cut reasoning and forcing an answer
  scored 0.44, below chance.
- An output that runs out of tokens again stays `failed`.

## Consequences

- Nearly every sentence has a decision from at least one model. What still fails keeps `decision = failed` and its
  `failure`, in both rounds alike.
- `unlabelled` holds only the texts the splitter left whole ([ADR 0005](0005-unsplit-texts.md)).
- The repair ran once, for v4.0. Its code is in git history, at
  [`bd88089`](https://github.com/NoeFlandre/PAMPA/tree/bd8808902f34cf02847ab6a97a226c7419bfe3f6/packages/corpus).
