"""Look at every site before a run: what its home still takes, its Hub token, jobs left, free GPUs.

`python3 -m pampa_common.dispatch.look [SITE...]`, from a frontend, only reads. It prints the answers of the
sites as they are (`quota -w` and the largest folders), to compare with what the launcher understands of them,
then one line per mark. It ends with status 1 if one fails. Standard library only.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from pampa_common.dispatch.grid import Grid, GridError
from pampa_common.log import say
from pampa_common.marks import Mark, settle

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

SITES = ("nancy", "rennes", "sophia", "grenoble")
ROOM_GB = 19.0  # the Assessment's model, 18 GB, and what a launcher keeps free
QUOTA = "quota -w 2>&1 || true"
LARGEST = "du -sm .[!.]* .cache/* * 2> /dev/null | sort -n | tail -n 15"
OWNER_ONLY = '[ "$(stat -c %a .hf_token)" = 600 ]'
# The token goes through a pipe: in the arguments of curl, every user of the frontend could read it.
ACCEPTED = (
    """printf 'header = "Authorization: Bearer %s"' "$(cat .hf_token)" """
    "| curl -sf -o /dev/null -K - https://huggingface.co/api/whoami-v2"
)


def look(grid: Grid, site: str, room_gb: float) -> Iterator[Mark]:
    """The marks of one site. One that stops answering fails, and has no more of them."""
    try:
        say(f"{site}: quota\n{grid.on(site, QUOTA)}")
        say(f"{site}: largest folders, in MB\n{grid.on(site, LARGEST)}")
        yield Mark(f"{site}: GB free in the home", grid.room_gb(site), room_gb)
        yield Mark(f"{site}: token only its owner can read", float(grid.passes(site, OWNER_ONLY)), 1)
        yield Mark(f"{site}: token the Hub accepts", float(grid.passes(site, ACCEPTED)), 1)
        jobs = grid.jobs(site)
        for job in jobs:
            say(f"{site}: job {job.id} {job.name} is {job.state}")
        yield Mark(f"{site}: no job left", float(not jobs), 1)
        free = grid.free_gpus(site)
        say(f"{site}: free GPUs: {dict(free)}")
        yield Mark(f"{site}: free GPUs", free.total())
    except GridError as error:
        say(f"{site}: {error}")
        yield Mark(f"{site}: answers", 0, 1)


def main(argv: Sequence[str] | None = None) -> None:
    """Look at the sites. Status 1 if a mark fails."""
    parser = argparse.ArgumentParser(description="Look at every site before a run: it only reads.")
    parser.add_argument("sites", nargs="*", default=SITES, metavar="SITE")
    parser.add_argument(
        "--room", type=float, default=ROOM_GB, metavar="GB", help="least free space in a home"
    )
    args = parser.parse_args(argv)
    grid = Grid()
    settle([mark for site in args.sites for mark in look(grid, site, args.room)])


if __name__ == "__main__":
    main()
