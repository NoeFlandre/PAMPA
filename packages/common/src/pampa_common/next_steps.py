"""What is out of date in a new version of a dataset, and the steps to run, in order.

It compares two versions of a dataset, file by file, with the list of how each file is made (``steps.toml``,
``pampa_common.steps``). It only reads: it starts no job and changes nothing on the Hub. For each step:

- the files it uses are the same in both versions: there is nothing to do.
- they changed and what it makes did not: it is **to run**.
- both changed: the footers of the new tables say which command made them, and from which version
  (``pampa_common.made_by``). When that version has the same files as the new one, the step is **done**. When
  it does not, the step is **to run**. When the footers do not say, or the files have none (an image, a
  page), the step is **to check**: the report never guesses.
- some files name themselves the version they were made from (``says``): that version is compared instead.

A step that uses what a step to run makes is to run after it. The report says which files differ, not which
rows: ``needs`` tells what matters in them.

Usage, with the ``[tools]`` extra: ``python -m pampa_common.next_steps ROOT corpus --revision refs/pr/N``.
``--since`` names the version to compare with (default: the newest release), and ``--changed 'texts/osm/**'``
asks what a change of these files would need, before making it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import chain, product
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from pampa_common import made_by, parquet, retry, steps
from pampa_common.hub import Hub, RevisionNotFoundError

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

    from pampa_common.steps import Plan, Step

FOOTERS = 20  # tables read for one step and one part: each is a few requests
READERS = 8  # tables read at once
RUN, CHECK, DONE = "to run", "to check", "done"
_SHORT = 7  # digits of a commit in the report
_COMMIT = re.compile(r"[0-9a-f]{40}")
_PULL_REQUEST = re.compile(r"refs/pr/(\d+)")

Files = dict[str, str]  # the content id of each file, by its path


class Finding(NamedTuple):
    """What the report says of one step, or of one part of it (``part``: one platform, one pool)."""

    state: str
    part: str
    reason: str


@dataclass
class Versions:
    """The two versions that are compared, and what the Hub tells of the others that files name."""

    repo: str
    since: str
    revision: str
    old: Files
    new: Files
    hub: Hub = field(default_factory=Hub)
    _others: dict[str, Files | None] = field(default_factory=dict)
    _footers: dict[str, dict[str, str]] = field(default_factory=dict)

    def at(self, commit: str) -> Files | None:
        """The files of the version ``commit``, None when the Hub no longer has it."""
        if commit not in self._others:
            try:
                self._others[commit] = self.hub.contents(self.repo, commit)
            except RevisionNotFoundError:
                self._others[commit] = None
        return self._others[commit]

    def footers(self, paths: Sequence[str]) -> list[dict[str, str]]:
        """What the footer of each of these tables of the new version says, each read once."""
        with ThreadPoolExecutor(READERS) as pool:
            unread = [path for path in paths if path not in self._footers]
            self._footers.update(zip(unread, pool.map(self._footer, unread), strict=True))
        return [self._footers[path] for path in paths]

    def _footer(self, path: str) -> dict[str, str]:
        def read() -> dict[str, str]:
            with self.hub.open(f"datasets/{self.repo}@{self.revision}/{path}") as file:
                return parquet.footer(file)

        return retry.retry(read)

    def named(self, says: str) -> str:
        """The version that the file and key ``says`` (``explorer/meta.json#revision``) name."""
        path, _, key = says.partition("#")
        return str(json.loads(self.hub.read(self.repo, path, revision=self.revision))[key])


def _of(files: Iterable[str], patterns: Iterable[str], part: Mapping[str, str]) -> set[str]:
    """The ``files`` that ``patterns`` name for one ``part`` of a step."""
    filled = [steps.fill(pattern, part) for pattern in patterns]
    return {path for path in files if any(steps.parts(pattern, path) is not None for pattern in filled)}


def _differ(one: Files, other: Files, paths: Iterable[str]) -> list[str]:
    """The ``paths`` that are not the same in both versions."""
    return sorted(path for path in paths if one.get(path) != other.get(path))


def _parts(step: Step, files: Iterable[str]) -> list[dict[str, str]]:
    """The parts of a step: each platform, model or pool that its files, or those it uses, name.

    A part of the files it uses counts when it has every name that a file it makes needs, so photos of a new
    platform show that its captions are missing.
    """
    needed = {frozenset(re.findall(r"\{(\w+)\}", made)) for made in step.makes}
    found = map(dict, _named_parts([*step.makes, *step.uses], files))
    return [part for part in found if _counts(part, needed, step.skips)]


def _named_parts(patterns: Iterable[str], files: Iterable[str]) -> list[tuple[tuple[str, str], ...]]:
    """Each set of parts that ``patterns`` find in the names of ``files``, once and in order."""
    named = (steps.parts(pattern, path) for pattern, path in product(patterns, files))
    return sorted({tuple(sorted(part.items())) for part in named if part is not None})


def _counts(part: Mapping[str, str], needed: Collection[frozenset[str]], skips: Iterable[str]) -> bool:
    return frozenset(part) in needed and set(skips).isdisjoint(part.values())


def _own(step: Step, part: Mapping[str, str]) -> list[str]:
    """The files that ``step`` uses for one ``part`` alone, not for all of them."""
    if not part:
        return list(step.uses)
    return [used for used in step.uses if any(f"{{{name}}}" in used for name in part)]


def _records(footer: Mapping[str, str], command: str) -> list[Mapping[str, str]]:
    """What a footer says of each run of ``command``: the last one, then those of a file rewritten since."""
    records = [footer, *json.loads(footer.get(made_by.EARLIER, "[]"))]
    return [record for record in records if command in record.get(made_by.COMMAND, "").split()]


def _commits(footer: Mapping[str, str], step: Step, repo: str) -> list[str]:
    """The versions of ``repo`` that the command of ``step`` read to make a file, as its footer says."""
    records = _records(footer, step.command)
    read = chain.from_iterable(json.loads(record.get(made_by.INPUTS, "[]")) for record in records)
    found = (re.fullmatch(rf"{re.escape(repo)}@({_COMMIT.pattern})", one) for one in read)
    return [one[1] for one in found if one]


def _may_be_silent(step: Step, read: int) -> int:
    """How many of the tables ``read`` may name no version: a step that adds to its own files leaves some."""
    return read - 1 if set(step.uses) <= set(step.makes) else 0


def _spread(paths: Sequence[str], most: int) -> list[str]:
    """At most ``most`` of ``paths``, from the first to the last."""
    return [paths[n * len(paths) // most] for n in range(most)] if len(paths) > most else list(paths)


class _Report:
    """The findings of every step, in order. A step that is to run changes the files it makes."""

    def __init__(self, plan: Plan, versions: Versions) -> None:
        self.versions = versions
        self.files = sorted({*versions.old, *versions.new})
        self.remade: dict[str, str] = {}  # each file that a step to run makes again, and the step's name
        self.findings = [(step, list(self._step(step))) for step in plan.steps]

    def _step(self, step: Step) -> Iterator[Finding]:
        remade: dict[str, str] = {}
        for part in _parts(step, [*self.files, *self.remade]):
            made = _of(self.files, step.makes, part)
            finding = self._part(step, part, made)
            if finding is None:
                continue
            yield finding
            if finding.state == RUN:
                missing = [steps.example(steps.fill(pattern, part)) for pattern in step.makes[: not made]]
                remade |= dict.fromkeys([*made, *missing], step.name)
        self.remade |= remade

    def _part(self, step: Step, part: Mapping[str, str], made: set[str]) -> Finding | None:
        if self._never(step, part, made):
            return None
        name = " ".join(part.values())
        if before := _of(self.remade, step.uses, part):
            makers = dict.fromkeys(self.remade[path] for path in sorted(before))
            return Finding(RUN, name, f"made again after {_listed(makers)}")
        used = _of(self.files, step.uses, part)
        if step.says.partition("#")[0] in self.versions.new:
            return self._named(step, used)
        return self._compared(step, name, used, made)

    def _never(self, step: Step, part: Mapping[str, str], made: set[str]) -> bool:
        """Whether the files of ``part`` were not made before either: photos have no places."""
        return not made and bool(_of(self.versions.old, _own(step, part), part))

    def _compared(self, step: Step, name: str, used: set[str], made: set[str]) -> Finding | None:
        """Compare what the step uses, then what it makes, in the two versions."""
        old, new = self.versions.old, self.versions.new
        changed = _differ(old, new, used)
        if not changed:
            return None
        ours = [path for path in _differ(old, new, made) if path in new]
        if not ours:
            return Finding(
                RUN, name, f"{_count(changed)} changed since {self.versions.since}, but this did not"
            )
        state, reason = self._made(step, used - made, ours)
        return Finding(state, name, reason)

    def _named(self, step: Step, used: set[str]) -> Finding:
        """Compare with the version that the files of ``step`` name themselves."""
        version = self.versions.named(step.says)
        files = self.versions.at(version)
        if files is None:
            return Finding(CHECK, "", f"it names version {version[:_SHORT]}, which the Hub no longer has")
        used |= _of(files, step.uses, {})
        changed = _differ(files, self.versions.new, used)
        if changed:
            return Finding(RUN, "", f"made from {version[:_SHORT]}, and {_count(changed)} changed since")
        return Finding(DONE, "", f"made from {version[:_SHORT]}, which has the same files")

    def _made(self, step: Step, used: set[str], new: list[str]) -> tuple[str, str]:
        """Whether the ``new`` files of ``step`` come from the files it uses as they are now."""
        tables = sorted(_of(new, ["**/*.parquet"], {}))
        if not tables:
            return CHECK, "changed too, but its files cannot say what they were made from"
        read = [
            _commits(footer, step, self.versions.repo)
            for footer in self.versions.footers(_spread(tables, FOOTERS))
        ]
        named = list(filter(None, read))
        silent = len(read) - len(named)
        if silent > _may_be_silent(step, len(read)):
            return CHECK, f"changed too, but {silent} of {len(read)} tables read do not say from what"
        if older := self._older(named, used):
            return RUN, f"{older} of {len(named)} tables read were made from older files"
        return DONE, f"made from the files as they are now ({len(named)} of {len(tables)} new tables read)"

    def _older(self, named: Iterable[Iterable[str]], used: set[str]) -> int:
        """How many tables were made from no version that has the ``used`` files as they are now."""
        return sum(not any(self._same(commit, used) for commit in commits) for commits in named)

    def _same(self, commit: str, used: set[str]) -> bool:
        files = self.versions.at(commit)
        return files is not None and not _differ(files, self.versions.new, used)


def _listed(names: Iterable[str], most: int = 6) -> str:
    """The first names, and how many others there are."""
    shown = list(names)
    others = f" and {len(shown) - most} more" if len(shown) > most else ""
    return ", ".join(shown[:most]) + others


def _count(paths: Sequence[str]) -> str:
    """How many files of each top folder ``paths`` has: ``data (381), polygons/shapes (14)``."""
    folders: dict[str, int] = defaultdict(int)
    for path in paths:
        folders["/".join(path.split("/")[:-1][:2]) or path] += 1
    return _listed(f"{folder} ({count})" for folder, count in sorted(folders.items()))


def _by_reason(findings: Sequence[Finding]) -> Iterator[str]:
    """One line per reason, with the parts it holds for."""
    parts = defaultdict(list)
    for _, part, reason in findings:
        parts[reason].append(part)
    for reason, named in parts.items():
        yield f"   {_listed(filter(None, named))}: {reason}" if any(named) else f"   {reason}"


def _commands(step: Step, revision: str) -> Iterator[str]:
    """The commands of ``step`` with the pull request and the version filled in, and what to know first."""
    if step.needs:
        yield f"   Only for: {step.needs}."
    if step.note:
        yield f"   Note: {step.note}"
    if step.run:
        yield f"   {step.on}:"
        yield from (f"     {_filled(run, revision)}" for run in step.run)


def _filled(run: str, revision: str) -> str:
    pull = _PULL_REQUEST.fullmatch(revision)
    return run.replace("<revision>", revision).replace("<n>", pull[1] if pull else "<n>")


def _block(number: int, step: Step, findings: Sequence[Finding], revision: str) -> str:
    """One step of the report: its worst state, why, and its commands."""
    state = RUN if any(finding.state == RUN for finding in findings) else CHECK
    return "\n".join([f"{number}. {step.name} ({state})", *_by_reason(findings), *_commands(step, revision)])


def _held(findings: Iterable[Finding], states: Collection[str]) -> list[Finding]:
    return [finding for finding in findings if finding.state in states]


def _states(report: _Report, *states: str) -> list[tuple[Step, list[Finding]]]:
    """The steps with a finding in one of ``states``, and those findings."""
    held = ((step, _held(findings, states)) for step, findings in report.findings)
    return [(step, findings) for step, findings in held if findings]


def _number(version: str) -> tuple[int, ...]:
    return tuple(map(int, re.findall(r"\d+", version)))


def newest(hub: Hub, repo: str) -> str:
    """The newest release of a dataset, by the number in its tag."""
    return max(hub.releases(repo), key=_number)


def _reads(plan: Plan) -> list[list[str]]:
    """Each other dataset that the steps of ``plan`` read, and its version."""
    return [read.split("@") for read in dict.fromkeys(chain.from_iterable(step.reads for step in plan.steps))]


def _short(version: str) -> str:
    return version[:_SHORT] if _COMMIT.fullmatch(version) else version


def _outside(plan: Plan, plans: Mapping[str, Plan], hub: Hub) -> Iterator[str]:
    """The other datasets that ``plan`` reads at a fixed version, and those that read it."""
    others = {other.repo: dict(_reads(other)) for other in plans.values()}
    for repo, version in _reads(plan):
        last = f", its newest version is {newest(hub, repo)}" if repo in others else ""
        yield f"- It reads {repo} at {_short(version)}, fixed in the code{last}."
    for other in filter(lambda other: plan.repo in others[other], others):
        yield f"- {other} reads it at a version fixed in its code: nothing there changes by itself."


def _section(title: str, lines: Sequence[str], sep: str = "\n") -> list[str]:
    return [f"{title}\n\n{sep.join(lines)}"] if lines else []


def _done(report: _Report) -> Iterator[str]:
    for step, findings in _states(report, DONE):
        yield f"- {step.name}"
        yield from _by_reason(findings)


def _unknown(plan: Plan, files: Collection[str]) -> list[str]:
    """The ``files`` that no step makes."""
    return sorted(set(files) - _of(files, chain.from_iterable(step.makes for step in plan.steps), {}))


def report(plan: Plan, plans: Mapping[str, Plan], versions: Versions) -> str:
    """The whole report, as text."""
    found = _Report(plan, versions)
    changed = _differ(versions.old, versions.new, found.files)
    todo = enumerate(_states(found, RUN, CHECK), start=1)
    blocks = [_block(number, step, findings, versions.revision) for number, (step, findings) in todo]
    return "\n\n".join(
        [
            f"{plan.repo}: {versions.revision} compared with {versions.since}",
            f"Changed files: {_count(changed) or 'none'}",
            f"Not shown: what was already out of date in {versions.since}.",
            *_section("STEPS, in this order", blocks or ["Nothing to run."], "\n\n"),
            *_section("DONE", list(_done(found))),
            *_section("FILES THAT NO STEP MAKES (add them to steps.toml)", _unknown(plan, versions.new)),
            *_section("OTHER DATASETS", list(_outside(plan, plans, versions.hub))),
            *_section("LAST", [_filled(last, versions.revision) for last in plan.finally_]),
        ]
    )


def _options(argv: Sequence[str], root: Path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="next_steps", description=(__doc__ or "").partition("\n")[0])
    parser.add_argument("dataset", choices=steps.read(root))
    parser.add_argument("--revision", default="main", help="the new version: refs/pr/N, a tag or a commit")
    parser.add_argument("--since", help="the version to compare with (default: the newest release)")
    parser.add_argument("--changed", nargs="*", default=[], help="files to take as changed, as texts/osm/**")
    return parser.parse_args(argv)


def main(argv: Sequence[str]) -> int:
    """Entry point: ``python -m pampa_common.next_steps ROOT DATASET [options]`` prints the report."""
    root = Path(argv[0])
    options, plans, hub = _options(argv[1:], root), steps.read(root), Hub()
    plan = plans[options.dataset]
    since = options.since or newest(hub, plan.repo)
    old, new = (hub.contents(plan.repo, version) for version in (since, options.revision))
    supposed = _of(new, options.changed, {})
    new |= {path: f"{new[path]} changed" for path in supposed}
    print(report(plan, plans, Versions(plan.repo, since, options.revision, old, new, hub)))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
