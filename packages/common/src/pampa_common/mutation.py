"""Fail when the mutation score falls below a floor.

The score is the share of mutants the tests caught: killed, timed out or crashed, over every mutant that ran.
Skipped mutants do not count. A timeout or a crash can also come from a busy machine, so ``make mutate`` runs
those mutants a second time before the score is read. The ones left are named apart in the verdict. The floor
only goes up: when the score is a point or more above it, the verdict asks to raise it.

Usage, after ``mutmut export-cicd-stats``:
``python -m pampa_common.mutation mutants/mutmut-cicd-stats.json 0.95``.
"""

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Self

RAISE_STEP = 0.01  # a score this far above the floor asks to raise the floor


@dataclass(frozen=True)
class Stats:
    """The mutant counts of one mutmut run."""

    killed: int
    hung: int  # timed out or crashed: caught, but by no assertion
    missed: int
    unchecked: int  # the run stopped before it had their result

    @classmethod
    def from_json(cls, counts: dict[str, int]) -> Self:
        """Read the counts that ``mutmut export-cicd-stats`` writes; a missing count is 0."""

        def total(*names: str) -> int:
            return sum(counts.get(name, 0) for name in names)

        killed = total("killed")
        hung = total("timeout", "segfault")
        missed = total("survived", "no_tests", "suspicious")
        return cls(
            killed=killed,
            hung=hung,
            missed=missed,
            unchecked=max(0, total("total") - killed - hung - missed - total("skipped")),
        )

    @property
    def score(self) -> float:
        """The share of mutants caught; 1 when no mutant ran."""
        caught = self.killed + self.hung
        ran = caught + self.missed
        return caught / ran if ran else 1.0


def verdict(stats: Stats, floor: float) -> tuple[bool, str]:
    """Return whether the run passes the floor, and the line that says so."""
    if stats.unchecked:
        return False, f"{stats.unchecked} mutants without a result: the score is not a result"
    line = f"mutation score {stats.score:.1%}"
    if stats.hung:
        line += f" ({stats.hung} caught only because the tests hung or crashed)"
    if stats.score < floor:
        return False, f"{line} is below the floor of {floor:.1%}: kill the survivors (mutmut results)"
    line += f" (floor {floor:.1%})"
    if stats.score >= floor + RAISE_STEP:
        line += f": raise MUTATION_FLOOR to {math.floor(stats.score * 100) / 100:.2f} in the Makefile"
    return True, line


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.mutation <stats.json> <floor>``."""
    stats = Stats.from_json(json.loads(Path(argv[0]).read_text(encoding="utf-8")))
    ok, line = verdict(stats, float(argv[1]))
    print(line)  # noqa: T201
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
