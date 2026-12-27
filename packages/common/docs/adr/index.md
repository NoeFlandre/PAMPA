# Decisions

Each record states one decision that shapes the code: the problem, the choice and what it costs. To change a decision,
write a new record that says which one it replaces, and delete the old one: the git history keeps it. A number is
never used twice.

| # | Decision, for every package |
| --- | --- |
| [0001](0001-one-door-to-the-hub.md) | All Hub access goes through `pampa_common.hub` |
| [0002](0002-jobs-run-from-container-images.md) | Grid'5000 jobs run from container images on the Hugging Face registry |
| [0003](0003-frontend-tools-are-standard-library.md) | What runs on a frontend uses the standard library only |

The decisions of one package are in its own docs: [Corpus](https://noeflandre.github.io/PAMPA/corpus/adr/),
[Photos](https://noeflandre.github.io/PAMPA/photos/adr/), [Assessment](https://noeflandre.github.io/PAMPA/assessment/adr/).

A record is short and has this outline:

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
