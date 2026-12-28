"""What the app shows as HTML: photo cards and the header above those of a cell.

Every text from the data is escaped, and only ``http(s)`` links are kept. A browser asks for
a thumbnail when its card comes on the screen.
"""

from html import escape

from explorer_base.headers import Words, count, link, report, score
from explorer_base.tools import quoted

PLATFORMS = {
    "flickr": "Flickr",
    "mapillary": "Mapillary",
    "inaturalist": "iNaturalist",
    "wikimedia": "Wikimedia",
    "snapshotusa": "Snapshot USA",
    "wildobs": "WildObs",
    "iwildcam": "iWildCam",
    "wildlife_insights": "Wildlife Insights",
}
CAPTIONERS = {"caption_gemma4": "Gemma 4 E4B", "caption_lfm3_vl": "LFM3-VL 2B"}

WORDS = Words(
    dataset="https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos",
    noun="photo",
    vectors="captions",
    open_match="see its photos",
    open_place="see its photos",
    nowhere="photo",
    too_few="This cell has too few photos to compare.",
)


def _link(url: str | None, text: str) -> str:
    """``text``, as a link when ``url`` is a web address."""
    return link(url, text) or escape(text)


def card(row: dict, thumb: str, revision: str) -> str:
    """One photo: its thumbnail (at address ``thumb``), both captions, its platform, licence and credit.

    A last link reports it as wrong, at this ``revision`` of the dataset.
    """
    captions = "".join(
        f'<p class="gx-text"><b class="gx-model">{name}</b> {escape(row[key] or "")}</p>'
        for key, name in CAPTIONERS.items()
    )
    platform = PLATFORMS.get(row["platform"], row["platform"])
    return (
        f'<article class="gx-card gx-photo">{score(row)}'
        f'<img class="gx-thumb" alt="{escape(platform)} photo" loading="lazy" src="{escape(thumb)}">'
        f"<div>{captions}"
        f'<footer><span class="gx-badge gx-{escape(row["platform"])}">{escape(platform)}</span> '
        f"{_link(row['license_url'], row['license_name'])} · {_link(row['page'], row['credit'])} · "
        f"{report(f'{row["platform"]} {row["photo_id"]}', row['page'] or '', revision, WORDS)}"
        f"</footer></div></article>"
    )


def entry(row: dict) -> dict:
    """One photo as an AI assistant reads it. Its link shows the photo and names its author."""
    return {
        "captions": {name: quoted(row[key] or "") for key, name in CAPTIONERS.items()},
        "platform": PLATFORMS.get(row["platform"], row["platform"]),
        "lat": round(row["lat"], 5),
        "lon": round(row["lon"], 5),
        "licence": row["license_name"],
        "licence_link": row["license_url"],
        "credit": row["credit"],
        "link": row["page"],
    }


def cell_header(info: dict, shown: int) -> str:
    """Above a cell's photos: how many the dataset has, per platform, and how many of the sample are shown."""
    parts = [f"{PLATFORMS[p]} {info[p]:,}" for p in PLATFORMS if info.get(p)]
    return (
        f'<div class="gx-head"><h2>{count(info["relevant"], "photo")} in this cell</h2>'
        f"<p>{' · '.join(parts)}</p>"
        f'<p class="gx-muted">Showing {shown:,} of the {info["sampled"]:,} sampled here.</p></div>'
    )
