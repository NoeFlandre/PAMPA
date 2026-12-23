"""One-off: the maps of ``sources/inaturalist/`` from the upstream card at resolution 5 (PAMPA#311).

``sources/inaturalist/`` keeps the upstream iNaturalist card. Its three maps were an old copy, drawn at H3
resolution 4 from values of resolution 5; the upstream dataset now draws them at resolution 5, as every map of
the PAMPA datasets. They are copied from the upstream tag `UPSTREAM_TAG`, with the card's text on the maps,
into a pull request on the dataset in one commit. Remove this module once the pull request is merged.
"""

from __future__ import annotations

from pampa_common.log import say

from pampa_photos import hub
from pampa_photos.config import work_root
from pampa_photos.landscape import UPSTREAM

UPSTREAM_TAG = "v2.0.1"  # the maps in the shared style (PAMPA#389)
FOLDER = "sources/inaturalist"
README = f"{FOLDER}/README.md"
MAPS = tuple((f"assets/{name}.png", f"{FOLDER}/assets/{name}.png") for name in ("map", "diversity", "look"))
_OLD_START = "**Map 1, photos per cell.**"
MAP_TEXT = (
    "**Map 1, photos per cell.** For each H3 cell (resolution 5, about 250 km², the cell of the cap), "
    "the count of photos, at most 1,000. The three maps cover all 73,033,520 photos of the upstream `all` "
    "config, not only the photos at or above a threshold. Each shows the H3 cells of resolution 5 on the "
    "Equal Earth projection, which keeps the areas; light grey is land with no value, and white is sea."
)


def readme(text: str) -> str:
    """`text` with its paragraph on Map 1 replaced by the upstream card's."""
    start = text.find(_OLD_START)
    if start < 0:
        raise ValueError(f"no paragraph starting with {_OLD_START} in {README}")
    end = text.find("\n", start)
    return text[:start] + MAP_TEXT + (text[end:] if end >= 0 else "")


def main() -> None:  # pragma: no cover
    """Command line: the upstream maps and the card's text on them."""
    api, _ = hub.connect()
    work = work_root() / "inat-source-maps"
    adds = [
        (hub.download_file(UPSTREAM, upstream, work, revision=UPSTREAM_TAG), path) for upstream, path in MAPS
    ]
    card = work / "README.md"
    card.write_text(readme(hub.fetch_bytes(README, revision=hub.head()).decode()), encoding="utf-8")
    adds.append((card, README))
    hub.commit(api, adds, [], f"{FOLDER}: the upstream maps at resolution 5 (PAMPA#311)")
    say({"files": len(adds)})
