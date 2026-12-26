# Decisions

Each record states one decision that shapes the code: the problem, the choice and what it costs. A record is
never edited to change its decision. A new record replaces it and says which one it replaces.

| # | Decision | Status |
| --- | --- | --- |
| [0001](0001-hub-access-through-hub-py.md) | All Hub access goes through `pampa_corpus.hub` | Replaced by [`pampa_common.hub`](https://noeflandre.github.io/PAMPA/common/adr/0001-one-door-to-the-hub/) |
| [0002](0002-jobs-run-from-container-images.md) | Grid'5000 jobs run from container images on the Hugging Face registry | Accepted |
| [0003](0003-lfm-relevance-judge.md) | LFM2.5 with its DSpark draft judges land-use relevance | Accepted |
| [0004](0004-repair-failed-labels.md) | Failed labels are repaired in their round, and say how they were reached | Accepted |
| [0005](0005-unsplit-texts.md) | Texts the splitter left whole become sentences, or leave the release | Accepted |

A new record copies this outline:

```markdown
# NNNN. Title, as the decision

Status: Accepted (YYYY-MM-DD)

## Context
The problem and the forces on it, in a few sentences.

## Decision
What we do, stated as a rule.

## Consequences
What gets easier, what gets harder, and what would make us revisit it.
```
