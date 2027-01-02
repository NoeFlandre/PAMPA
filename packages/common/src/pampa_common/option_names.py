"""One name for each option of the three command lines, and the older names that still work.

``WORDS`` lists every option of ``pampa-corpus``, ``pampa-photos`` and ``pampa-assessment`` with what it
means. An option that means the same thing has the same name everywhere. ``OLD`` lists the names used before:
a command that gets one runs as usual and says which name to use now. They work in version 3.2 of the code,
and go away in the one after.

``make option-names`` checks the generated ``docs/commands.md`` of the packages against both lists. A new
option uses a word of the list, or adds its own with its meaning.

Usage, at the root of the repository: ``python -m pampa_common.option_names packages/*/docs/commands.md``.
Standard library only.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

WORDS = {
    # Versions of a dataset on the Hub
    "--revision": "the version of a dataset to read: a tag, a commit or refs/pr/N",
    "--pr": "the open pull request to work on: its number, or refs/pr/N",
    "--version": "the version of a dataset to write in its files, such as v2.2",
    "--propose": "open a pull request of the dataset with the result, a draft",
    "--publish": "send the result to the Hub, or only write it with --no-publish",
    # Folders and files
    "--folder": "the folder to read: a copy of a dataset, or what an earlier step wrote",
    "--root": "the folder of one evaluation run, read and written",
    "--out": "what the command writes: a folder or a file",
    "--work": "the work folder: downloads and files that only later steps read",
    "--inputs": "the folder of the inputs that are not on the Hub",
    "--file": "one file of the dataset, by its name on the Hub",
    "--model-dir": "the local copy of a model",
    "--code-dir": "the checkout of the code",
    "--token-file": "the file that holds the key of an outside service",
    # Inputs of a command that reads several folders or files, named by what they hold
    "--app": "the code of an explorer",
    "--compact": "the captions",
    "--index": "the index of the photos",
    "--legend": "the classes and their names",
    "--manifests": "the lists of the source extracts",
    "--matched": "the run of the original sentences",
    "--pbf": "the source extracts",
    "--raster": "the habitat map",
    "--translated": "the run of the translated sentences",
    "--counts": "the table of the counts, written",
    # What to work on
    "--source": "where the data comes from: a platform or a dataset",
    "--region": "a region of the extracts",
    "--neighbour": "a region whose extract overlaps the one rebuilt",
    "--unit": "one unit of the translation",
    "--vectors": "a folder of vectors of the dataset",
    "--embeddings": "check the vectors too",
    "--model": "a model, by its short name",
    "--task": "the classes to predict: eunis or worldcover",
    "--pool": "a published pool of the Assessment",
    "--round": "a labelling round",
    "--landuse": "which land-use decisions to keep",
    "--mode": "a way to run the labelling model",
    "--bucket": "the private storage of a job or of its check",
    "--space": "the Space to update",
    "--sample-repo": "the dataset that holds an explorer's sample",
    "--site": "a site of Grid'5000",
    "--only-index": "change the index and the flags only",
    "--code-only": "send the code only",
    "--cut-only": "only the answers that were cut off",
    "--check": "compare only, change nothing",
    "--lost": "read again what an earlier version could not, or its copy in an archive",
    "--broken": "add work that crashes, to see that the others go on",
    "--trial": "a few shards only, kept apart",
    # Time, share of the work and speed
    "--budget-minutes": "start nothing new after this many minutes",
    "--walltime-minutes": "the length of the job",
    "--poll-seconds": "the time between two looks at the sites",
    "--part": "one part of the work, K/N: the items whose number is K modulo N",
    "--parts": "the number of parts in which the Corpus is read",
    "--offset": "where in the list of shards to start",
    "--reverse": "take the shards from the last one back",
    "--workers": "how many things to do at once",
    "--processes": "how many programs to run at once",
    "--requests-per-second": "the most requests to send to the Hub in a second",
    "--max-running-requests": "how many requests the model answers at once",
    "--device": "the graphics card or the processor",
    "--dtype": "the precision of the model's numbers",
    "--gpu": "the name of the graphics card",
    "--gpu-memory-gb": "the memory of the graphics card, in GB",
    "--gpu-memory-mib": "the memory of the graphics card, in MiB",
    # Size of a sample or of an answer
    "--limit": "stop after this many items",
    "--sample": "how many items to draw",
    "--at-least": "the share of rows that must be the same",
    "--expect": "how many items there must be",
    "--oversample": "how many items to draw before the choice",
    "--seed": "the seed of the draw",
    "--carried": "how many texts are known to have no polygon",
    "--max-tokens": "the longest text the model reads",
    "--max-new-tokens": "the longest answer of the model",
    # How to run a model or a score
    "--nllb": "the converted translation model",
    "--draft": "speed up the model with its draft",
    "--prompt-version": "the version of the prompt",
    "--thresholds": "compute the thresholds of the scores",
    "--calibrate": "fit the calibration of the scores",
    # What a job writes down about itself
    "--job": "the number of the job",
    "--name": "the name of the launcher",
    "--code-commit": "the commit of the code",
    "--try-again": "forget first the shards that were given up",
}

ANY = "*"  # every command of the program

OLD: Mapping[str, Mapping[str, Mapping[str, str]]] = {
    "pampa-corpus": {
        ANY: {"--minutes": "--budget-minutes", "--release": "--revision", "--scratch": "--work"},
        "embed-fill": {"--folder": "--vectors"},
        "embed-plan": {"--folder": "--vectors"},
        "explorer-build": {"--target": "--sample"},
        "explorer-publish": {"--data": "--folder"},
        "geofabrik-map": {"--cells": "--folder"},
    },
    "pampa-photos": {
        "caption": {"--work-dir": "--work"},
        "caption-embed-queue": {"--work-dir": "--work"},
        "card": {"--no-upload": "--no-publish"},
        "dispatch": {"--stage": "--work"},
        "explorer": {"--parts": "--processes"},
    },
    "pampa-assessment": {
        ANY: {"--snapshot": "--folder"},
        "knn-vectors": {"--files": "--limit"},
        "label-corpus-eunis": {"--part": "--file"},
        "label-corpus-worldcover": {"--part": "--file"},
        "photo-root": {"--captioner": "--model", "--prepared": "--folder"},
        "prepare-translated": {"--source": "--folder"},
        "publish-corpus-labels": {"--labels": "--task", "--out": "--folder"},
        "work": {"--memory-mib": "--gpu-memory-mib"},
    },
}

# The command whose two options are now one: ``--shard 3 --shards 8`` is ``--part 3/8``.
SHARDED = ("pampa-corpus", "geofabrik-count")

_COMMAND = re.compile(r"^###? `(pampa-[\w-]+) ([\w -]+)`$", re.MULTILINE)
_DECLARED = re.compile(r"^\* `(-[^`]*)`", re.MULTILINE)
_NAME = re.compile(r"--[a-z][\w-]*")


def _renamed(program: str, command: str) -> dict[str, str]:
    """The old names of the options of a command, to the names of today."""
    commands = OLD.get(program, {})
    renamed: dict[str, str] = {}
    renamed.update(commands.get(ANY, {}))
    renamed.update(commands.get(command.partition(" ")[0], {}))
    return renamed


def _tell(old: str, new: str) -> None:
    sys.stderr.write(f"{old} is now {new}. The old name still works in this version.\n")


def _part(args: Sequence[str]) -> list[str]:
    """``args`` with ``--part K/N`` in place of ``--shard K --shards N``."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--shard")
    parser.add_argument("--shards")
    old, others = parser.parse_known_args(args)
    if old.shard is None and old.shards is None:
        return list(args)
    _tell("--shard K --shards N", "--part K/N")
    return [*others, "--part", f"{old.shard or 0}/{old.shards or 1}"]


def _command(args: Sequence[str]) -> str:
    """The name of the command: the first of ``args`` that is not an option."""
    return next((arg for arg in args if not arg.startswith("-")), "")


def _new(renamed: dict[str, str], arg: str) -> str:
    """``arg`` with the name of today, with or without its ``=value``."""
    name, equals, value = arg.partition("=")
    return f"{renamed.get(name, name)}{equals}{value}"


def todays(program: str, args: Sequence[str]) -> list[str]:
    """``args`` with the names of today. Each old name found is said on the error output, once."""
    command = _command(args)
    if (program, command) == SHARDED:
        args = _part(args)
    renamed = _renamed(program, command)
    given = dict.fromkeys(arg.partition("=")[0] for arg in args)
    for old in filter(renamed.__contains__, given):
        _tell(old, renamed[old])
    return [_new(renamed, arg) for arg in args]


def _pages(pages: Sequence[str]) -> Iterator[tuple[str, str, set[str]]]:
    """Each command of the generated pages: its program, its name and its options."""
    for page in pages:
        pieces = list(map(str, _COMMAND.split(page)[1:]))
        for program, command, text in zip(pieces[::3], pieces[1::3], pieces[2::3], strict=True):
            names = {str(name) for line in _DECLARED.findall(text) for name in _NAME.findall(line)}
            yield program, command, names - {"--help"}


def _word(name: str) -> str:
    """The word of an option: ``--publish`` for ``--no-publish``."""
    return name.replace("--no-", "--", 1)


def _outdated(program: str, command: str, names: set[str]) -> Iterator[str]:
    """The options of a command that still have their old name."""
    renamed = _renamed(program, command)
    for old in sorted(names & renamed.keys()):
        yield f"{program} {command}: {old} is the old name of {renamed[old]}"


def _unknown(program: str, command: str, names: set[str]) -> Iterator[str]:
    """The options of a command that the list of words lacks."""
    for name in sorted(names):
        if _word(name) not in WORDS:
            yield f"{program} {command}: {name} is not in WORDS of option_names.py"


def _unused(options: Iterable[set[str]]) -> Iterator[str]:
    """The words that no command has."""
    used = {_word(name) for name in set().union(*options)}
    for word in WORDS:
        if word not in used:
            yield f"WORDS lists {word}, which no command has"


def _lacking(program: str, command: str, names: set[str]) -> Iterator[str]:
    """The new names in ``OLD`` that the command does not have."""
    for new in sorted(set(OLD[program][command].values()) - names):
        yield f"OLD turns a name of {program} {command} into {new}, which it lacks"


def flaws(pages: Sequence[str]) -> list[str]:
    """What is wrong in the option names of the commands of ``pages``, the generated ``docs/commands.md``."""
    found: list[str] = []
    options: dict[tuple[str, str], set[str]] = defaultdict(set)
    for program, command, names in _pages(pages):
        found += [*_outdated(program, command, names), *_unknown(program, command, names)]
        options[program, ANY] |= names
        options[program, command.partition(" ")[0]] |= names
    found += _unused(options.values())
    for program, commands in OLD.items():
        for command in commands:
            found += _lacking(program, command, options[program, command])
    return found


def main(paths: Sequence[str]) -> int:
    """Check the pages at ``paths``. 1 when a name is wrong."""
    found = flaws([Path(path).read_text(encoding="utf-8") for path in paths])
    print("\n".join(found) or f"{len(WORDS)} option names, one for each thing")  # noqa: T201
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
