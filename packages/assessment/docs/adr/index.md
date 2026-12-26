# Decisions

Each record states one decision that shapes the code: the problem, the choice and what it costs. A record is
never edited to change its decision. A new record replaces it and says which one it replaces.

| # | Decision | Status |
| --- | --- | --- |
| [0001](0001-hub-access-through-hub-py.md) | All Hub downloads go through `pampa_assessment.hub` | Replaced by [`pampa_common.hub`](https://noeflandre.github.io/PAMPA/common/adr/0001-one-door-to-the-hub/) |
| [0002](0002-jobs-run-from-container-images.md) | Grid'5000 jobs run from container images on the Hugging Face registry | Accepted |
| [0003](0003-balanced-sampling.md) | The evaluation order is a seeded round-robin over H3 cells | Accepted |
| [0004](0004-frontend-tools-are-standard-library.md) | Frontend tools use the standard library only | Accepted |
| [0005](0005-filters-flag-and-are-compared-with-matched-controls.md) | Noise filters flag sentences and are compared with size- and mix-matched controls | Retired |

<!-- allowed names: pampa_assessment.hub -->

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
