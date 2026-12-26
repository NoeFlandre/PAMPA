"""Dataset card: prose from TEMPLATE.md, statistics computed from the photo index.

Run:  HF_TOKEN=... python -m pampa_photos card [--no-upload]
      (writes dataset/README.md and dataset/stac/collection.json, then uploads them)

The inputs are read straight from the Hub, many files at once and only the columns the card uses, with no
copy of the dataset kept on disk. The same readers work on local files (write_card), which the tests use.
"""

from __future__ import annotations

import io
import json
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl
from pampa_common import countries
from pampa_common.card import code_reference
from pampa_common.citation import dataset_cff
from pampa_common.skeleton import changes, missing_legends

from pampa_photos import (
    attribution,
    hub,
    layout,
    location,
    markdown,
    packs,
    stac,
)
from pampa_photos.config import work_root
from pampa_photos.landscape_score import SCORE, load_thresholds
from pampa_photos.schema import FLAGS_DIR, LANDSCAPE
from pampa_photos.shape import wrap_max

if TYPE_CHECKING:
    from collections.abc import Callable

CARD_DIR = Path("dataset")
CODE_URL = "https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos"
CODE = f"[`packages/photos`]({CODE_URL})"  # the card's link to the code (``pampa_common.card``)
HERO = layout.HERO
# The figures kept in dataset/ and uploaded with the card: the hero and the caption-similarity figures.
ASSETS = (HERO, layout.CAPTION_AGREEMENT_HISTOGRAM, layout.CAPTION_AGREEMENT_MAP)
CARD_FOLDERS = ("index", FLAGS_DIR, "scores", "captions")  # what the card is built from
# The card's frozen structure in dataset/ (headings in order, table columns). Only generated numbers change
# between releases: a change of structure rewrites it in the same pull request
# (`python -m pampa_common.skeleton write dataset/README.md dataset/card.skeleton`).
SKELETON = "card.skeleton"
CITATION = "CITATION.cff"
_CHANGELOG_ROW = re.compile(r"^\| (v\d+(?:\.\d+)*) \| \d{4}-\d{2}-\d{2} \|", re.MULTILINE)
TOP_LICENSES = 8
NO_SHAPE = pl.DataFrame(schema={"platform": pl.String, "edge_score": pl.Float64, "is_360": pl.Boolean})
NO_SCORES = pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String, SCORE: pl.Float64})
LANDSCAPE_RANKS = ("1st", "2nd", "3rd", "4th", "5th", "6th")
CAPTION_COLUMNS = ["platform", "caption", "finish_reason", "n_new_tokens"]
NO_LENGTHS = pl.DataFrame(
    schema={
        "platform": pl.String,
        "chars": pl.UInt32,
        "words": pl.UInt32,
        "sentences": pl.UInt32,
        "tokens": pl.Int64,
        "cut": pl.Boolean,
    }
)
# A sentence ends with . ! or ? before a capital letter, a quote, or the end of the text ("e.g. snow" is one).
SENTENCE_END = r"""[.!?]+(?:\s+["'A-Z]|\s*$)"""
INDEX_COLUMNS = ["platform", "status", "bytes", "license", "embedded", "shard", "continent"]
INDEX_TEXT = ["platform", "status", "license", "shard", "continent"]  # categories: few values, 80M rows
SCORE_COLUMNS = ["platform", SCORE]


def totals(index: pl.DataFrame) -> dict[str, int]:
    """Photos in the index and how many have a stored image."""
    stored = int((index["status"] == "ok").sum())
    return {"photos": index.height, "stored": stored}


def platform_table(index: pl.DataFrame) -> str:
    """Per platform: the median size of the stored images (the summary table gives the counts)."""
    per = (
        index.group_by("platform")
        .agg(
            photos=pl.len(),
            median_kb=pl.col("bytes").filter(pl.col("status") == "ok").median() / 1000,
        )
        .sort(["photos", "platform"], descending=[True, False])
    )
    rows = [
        [r["platform"], "n/a" if r["median_kb"] is None else f"{r['median_kb']:.0f} KB"]
        for r in per.iter_rows(named=True)
    ]
    return markdown.table(["platform", "median size"], rows)


def _median_words(lengths: pl.DataFrame, name: str) -> pl.DataFrame:
    """Per platform: the median words per caption, in column `name`."""
    return lengths.group_by(_platform()).agg(pl.col("words").median().alias(name))


def _platform() -> pl.Expr:
    """`platform` as text, whether a table reads it as a category or not, so that tables join on it."""
    return pl.col("platform").cast(pl.String)


def _summary_row(name: str, r: dict[str, Any]) -> list[str]:
    """One row of the summary table."""
    share = r["stored"] / r["links"] if r["links"] else 0.0
    return [
        name,
        f"{r['links']:,}",
        f"{r['stored']:,} ({share:.1%})",
        f"{r['flagged']:,}",
        _number(r["gemma"], 0),
        _number(r["lfm"], 0),
    ]


def summary_table(
    index: pl.DataFrame, shape: pl.DataFrame, lengths: pl.DataFrame, lfm_lengths: pl.DataFrame
) -> str:
    """Per platform, then all: links, photos stored, 360s flagged, median words of each model's captions."""
    per = (
        index.group_by(_platform())
        .agg(links=pl.len(), stored=(pl.col("status") == "ok").sum())
        .join(shape.group_by(_platform()).agg(flagged=pl.col("is_360").sum()), on="platform", how="left")
        .join(_median_words(lengths, "gemma"), on="platform", how="left")
        .join(_median_words(lfm_lengths, "lfm"), on="platform", how="left")
        .with_columns(pl.col("flagged").fill_null(0))
        .sort(["links", "platform"], descending=[True, False])
    )
    total = {
        "links": index.height,
        "stored": int((index["status"] == "ok").sum()),
        "flagged": int(shape["is_360"].sum()),
        "gemma": lengths["words"].median(),
        "lfm": lfm_lengths["words"].median(),
    }
    rows = [_summary_row(r["platform"], r) for r in per.iter_rows(named=True)]
    headers = [
        "platform",
        "links",
        "stored",
        "360° flagged",
        "words per caption, Gemma (median)",
        "words per caption, LFM (median)",
    ]
    return markdown.table(headers, [*rows, _summary_row("**all**", total)])


def coverage(*, stored: int, embedded: int, gemma: int, lfm: int) -> str:
    """One sentence on the stored photos that have an image embedding and both captions."""
    if stored == embedded == gemma == lfm:
        return "Every stored photo has an image embedding and both captions."
    return (
        f"Of the {stored:,} stored photos, {embedded:,} have an image embedding, {gemma:,} a Gemma caption "
        f"and {lfm:,} an LFM caption."
    )


def status_table(index: pl.DataFrame) -> str:
    """Every status and the number of photos with it."""
    counts = index.group_by("status").len().sort(["len", "status"], descending=[True, False])
    rows = [[r["status"], f"{r['len']:,}"] for r in counts.iter_rows(named=True)]
    return markdown.table(["status", "photos"], rows)


def continent_table(index: pl.DataFrame) -> str:
    """The stored photos of each continent, most first, then those at sea (no continent), then all."""
    stored = index.filter(pl.col("status") == "ok")
    counts = (
        stored.group_by(pl.col("continent").cast(pl.String))
        .len()
        .sort([pl.col("continent").is_null(), "len", "continent"], descending=[False, True, False])
    )
    rows = [[r["continent"] or "empty (at sea)", f"{r['len']:,}"] for r in counts.iter_rows(named=True)]
    return markdown.table(["continent", "photos"], [*rows, ["**all**", f"{stored.height:,}"]])


def citation(card_text: str) -> str:
    """The dataset's ``CITATION.cff``, at the version of the card's newest changelog row.

    It names no license: each photo keeps its own, in its row (the card's "License").
    """
    return dataset_cff(
        repo_id=hub.REPO,
        title=stac.TITLE,
        abstract=stac.DESCRIPTION,
        version=_CHANGELOG_ROW.findall(card_text)[0],
        licenses=[],
        keywords=stac.KEYWORDS,
    )


def hub_licenses(index: pl.DataFrame) -> str:
    """The items of the card metadata's ``license`` list, the template writing the first ``- ``.

    The Hub ids of the stored photos' licenses, most photos first, then ``other`` for the licenses the Hub
    has no id for and for the photos whose image stays private.
    """
    stored = index.filter(pl.col("status") == "ok").group_by("license").len()
    counts: dict[str, int] = {}
    for raw, photos in stored.iter_rows():
        hub_id = attribution.hub_license(raw)
        if hub_id:
            counts[hub_id] = counts.get(hub_id, 0) + photos
    ids = sorted(counts, key=lambda hub_id: (-counts[hub_id], hub_id))
    return "\n- ".join([*ids, "other"])


def license_table(index: pl.DataFrame) -> str:
    """Licenses of the stored photos, most common first, each counted once whatever its spelling."""
    stored = index.filter(pl.col("status") == "ok")
    raw = stored.group_by("license").len()
    names = [_license_name(r) for r in raw["license"].cast(pl.String).to_list()]
    counts = (
        raw.with_columns(pl.Series("license", names, dtype=pl.String))
        .group_by("license")
        .agg(pl.col("len").sum())
        .sort(["len", "license"], descending=[True, False])
        .head(TOP_LICENSES)
    )
    rows = [[r["license"], f"{r['len']:,}"] for r in counts.iter_rows(named=True)]
    return markdown.table(["license", "stored photos"], rows)


def _license_name(raw: str | None) -> str:
    """The name a license shows in the card: its normalised name when known, else as written, or n/a."""
    found = attribution.license_of(raw)
    return found.name if found else (raw or "n/a")


def _kinds(raw: str | None) -> set[str]:
    """What a license asks of its reuse: "private" when it may not be shared, else the parts of its code."""
    found = attribution.license_of(raw)
    return set(found.code.split("-")) if found else {"private"}


def license_kinds(index: pl.DataFrame) -> dict[str, str]:
    """Stored photos with a private image, and those under a NonCommercial or NoDerivatives license."""
    stored = index.filter(pl.col("status") == "ok")
    kinds = {raw: _kinds(raw) for raw in stored["license"].unique().to_list()}
    names = {"private_images": "private", "nc_photos": "nc", "nd_photos": "nd"}
    return {
        name: f"{stored.filter(pl.col('license').is_in([r for r, k in kinds.items() if kind in k])).height:,}"
        for name, kind in names.items()
    }


def landscape_stats(index: pl.DataFrame) -> dict[str, str]:
    """The landscape subset: its photos, stored, refused by the host (404), not downloaded, and embedded."""
    landscape = index.filter(pl.col("platform") == LANDSCAPE)
    stored = landscape["status"] == "ok"
    return {
        "landscape_photos": f"{landscape.height:,}",
        "landscape_stored": f"{int(stored.sum()):,}",
        "landscape_refused": f"{int((landscape['status'] == 'http_404').sum()):,}",
        "landscape_not_attempted": f"{int((landscape['status'] == 'not_attempted').sum()):,}",
        "landscape_embedded": f"{int((stored & landscape['embedded']).sum()):,}",
    }


def _flag_totals(prefix: str, flags: pl.DataFrame, flagged: pl.Expr) -> dict[str, str]:
    """Photos checked and flagged, as the placeholders `<prefix>_checked` and `<prefix>_flagged`."""
    return {
        f"{prefix}_checked": f"{flags.height:,}",
        f"{prefix}_flagged": f"{int(flags.select(flagged.sum()).item()):,}",
    }


def shape_totals(shape: pl.DataFrame) -> dict[str, str]:
    """Photos checked for 360s, the 2:1 photos among them, the 360s, and the edge-score threshold."""
    threshold = wrap_max(shape)
    return {
        **_flag_totals("shape", shape, pl.col("is_360")),
        "shape_candidates": f"{int(shape['edge_score'].is_not_null().sum()):,}",
        "shape_threshold": "none" if threshold is None else f"{threshold:.2f}",
    }


def shape_table(shape: pl.DataFrame) -> str:
    """Per platform: the 2:1 candidates, and the 360s' share of the photos checked.

    The summary table gives the photos stored and the 360s, as counts.
    """
    per = (
        shape.group_by("platform")
        .agg(
            checked=pl.len(),
            candidates=pl.col("edge_score").is_not_null().sum(),
            flagged=pl.col("is_360").sum(),
        )
        .sort(["checked", "platform"], descending=[True, False])
    )
    rows = [
        [r["platform"], f"{r['candidates']:,}", f"{r['flagged'] / r['checked']:.2%}"]
        for r in per.iter_rows(named=True)
    ]
    return markdown.table(["platform", "2:1 candidates", "share"], rows)


LOCATION_FLAGS = [name for name, dtype in location.COLUMNS.items() if dtype == pl.Boolean]


def location_table(flags: pl.DataFrame) -> str:
    """Per location flag in `flags`: photos flagged, and their share of the photos it checked (not null)."""
    rows = []
    for name in (column for column in LOCATION_FLAGS if column in flags.columns):
        values = flags[name]
        checked = values.len() - values.null_count()
        flagged = int(values.sum())
        rows.append([f"`{name}`", f"{flagged:,}", f"{flagged / checked:.2%}" if checked else "n/a"])
    return markdown.table(["flag", "photos", "share"], rows)


def landscape_score_table(scores: pl.DataFrame, thresholds: dict[str, tuple[float, ...]]) -> str:
    """Per platform: its thresholds, and the photos at or above each one."""
    headers = ["platform", "thresholds", *(f"at or above the {r}" for r in LANDSCAPE_RANKS)]
    rows = []
    for source, values in thresholds.items():
        mine = scores.filter(pl.col("platform") == source)[SCORE]
        kept = [f"{int((mine >= t).sum()):,}" for t in values]
        rows.append([source, " / ".join(f"{t:.3g}" for t in values), *kept])
    return markdown.table(headers, rows)


def caption_stats(index: pl.DataFrame, captioned: set[str]) -> dict[str, str]:
    """The stored photos whose shard has its caption file (`captions/<shard>`), in all and per platform."""
    stored = index.filter(pl.col("status") == "ok").with_columns(
        captioned=pl.col("shard").is_in(sorted(captioned))
    )
    per = (
        stored.group_by("platform")
        .agg(stored=pl.len(), captioned=pl.col("captioned").sum())
        .sort(["stored", "platform"], descending=[True, False])
    )
    rows = [
        [r["platform"], f"{r['stored']:,}", f"{r['captioned']:,}", f"{r['captioned'] / r['stored']:.1%}"]
        for r in per.iter_rows(named=True)
    ]
    return {
        "captioned_photos": f"{int(stored['captioned'].sum()):,}",
        "captioned_shards": f"{len(captioned):,}",
        "caption_table": markdown.table(["platform", "stored photos", "captioned", "share"], rows),
    }


def caption_lengths(captions: pl.LazyFrame) -> pl.LazyFrame:
    """Per caption: characters, words (separated by spaces), sentences, tokens, and whether it was cut."""
    text = pl.col("caption")
    return captions.select(
        "platform",
        chars=text.str.len_chars(),
        words=text.str.count_matches(r"\S+"),
        sentences=text.str.count_matches(SENTENCE_END),
        tokens=pl.col("n_new_tokens"),
        cut=pl.col("finish_reason") == "length",
    )


def _number(value: object, digits: int) -> str:
    """`value` with `digits` decimals and thousands separators, or n/a when there is none."""
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _length_row(name: str, lengths: pl.DataFrame) -> list[str]:
    """One row of the caption length table."""
    return [
        name,
        _number(lengths["words"].mean(), 1),
        _number(lengths["chars"].mean(), 1),
        _number(lengths["sentences"].mean(), 1),
        _number(lengths["tokens"].mean(), 0),
        f"{int(lengths['cut'].sum()):,}",
    ]


def caption_text_stats(lengths: pl.DataFrame) -> dict[str, str]:
    """Totals and averages of the caption lengths, with a table per platform and a row for all."""
    words = lengths["words"]
    rows = [
        _length_row(source, lengths.filter(pl.col("platform") == source))
        for source in sorted(set(lengths["platform"]))
    ]
    rows.append(_length_row("**all**", lengths))
    headers = [
        "platform",
        "words, mean",
        "characters, mean",
        "sentences, mean",
        "tokens, mean",
        "cut at the budget",
    ]
    return {
        "caption_words_total": f"{int(words.sum()):,}",
        "caption_chars_total": f"{int(lengths['chars'].sum()):,}",
        "caption_words_range": "n/a" if words.is_empty() else f"{words.min():,} to {words.max():,}",
        "caption_length_table": markdown.table(headers, rows),
    }


def agreement_placeholders(data: dict[str, Any] | None) -> dict[str, str]:
    """The caption-agreement placeholders, from dataset/caption_agreement.json (see `caption_agreement`).

    None without that file: a template that uses none of them still renders.
    """
    if data is None:
        return {}
    platforms = [
        [
            row["platform"],
            *(f"{row[key]:.3f}" for key in ("mean", "median", "p05", "random_pair_mean")),
        ]
        for row in data["platforms"]
    ]
    return {
        "agreement_photos": f"{data['photos']:,}",
        "agreement_mean": f"{data['mean']:.3f}",
        "agreement_random_mean": f"{data['random_mean']:.3f}",
        "agreement_revision": str(data.get("revision", ""))[:7],
        "agreement_table": markdown.table(
            ["platform", "mean", "median", "5th percentile", "random pairs, mean"], platforms
        ),
    }


def render(
    index: pl.DataFrame,
    template: str,
    generated: date,
    *,
    shape: pl.DataFrame = NO_SHAPE,
    scores: pl.DataFrame = NO_SCORES,
    thresholds: dict[str, tuple[float, ...]] | None = None,
    captioned: set[str] | frozenset[str] = frozenset(),
    lengths: pl.DataFrame = NO_LENGTHS,
    lfm_lengths: pl.DataFrame = NO_LENGTHS,
    agreement: dict[str, Any] | None = None,
) -> str:
    """The card: the template with every statistic filled in.

    The statistics come from the index, the shape flags, the scores, the captioned shards, the caption
    lengths and the caption agreement (`caption_agreement`, read from layout.CAPTION_AGREEMENT).
    """
    counts = totals(index)
    share = counts["stored"] / counts["photos"] if counts["photos"] else 0.0
    embedded = int((index["embedded"] & (index["status"] == "ok")).sum())
    return template.format(
        generated=generated.isoformat(),
        index_rows=f"{index.height:,}",
        stored=f"{counts['stored']:,}",
        photos=f"{counts['photos']:,}",
        share=f"{share:.1%}",
        embedded=f"{embedded:,}",
        platform_table=platform_table(index),
        status_table=status_table(index),
        continent_table=continent_table(index),
        licenses=hub_licenses(index),
        license_table=license_table(index),
        **license_kinds(index),
        **landscape_stats(index),
        **shape_totals(shape),
        shape_table=shape_table(shape),
        location_table=location_table(shape),
        landscape_scored=f"{scores.height:,}",
        landscape_score_table=landscape_score_table(scores, thresholds or {}),
        **caption_stats(index, set(captioned)),
        **caption_text_stats(lengths),
        **{f"lfm_{key}": value for key, value in caption_text_stats(lfm_lengths).items()},
        **agreement_placeholders(agreement),
        ne_sha256=countries.SHA256,
        summary_table=summary_table(index, shape, lengths, lfm_lengths),
        coverage=coverage(
            stored=counts["stored"], embedded=embedded, gemma=lengths.height, lfm=lfm_lengths.height
        ),
        code=code_reference(CODE),
    )


def _each(paths: list[str], parse: Callable[[bytes], Any]) -> list[Any]:
    """`parse` of each local file, in the order of `paths`."""
    return [parse(Path(path).read_bytes()) for path in paths]


def read_index(paths: list[str]) -> pl.DataFrame:
    """The index parts, with the columns of INDEX_COLUMNS; INDEX_TEXT as categories."""
    frames = _each(
        paths,
        lambda data: pl.read_parquet(io.BytesIO(data), columns=INDEX_COLUMNS).with_columns(
            pl.col(INDEX_TEXT).cast(pl.Categorical)
        ),
    )
    return pl.concat(frames, rechunk=False)


def read_shape(paths: list[str]) -> pl.DataFrame:
    """The shape flags of the paths, or none when there is no path."""
    if not paths:
        return NO_SHAPE
    return pl.concat(_each(paths, lambda data: pl.read_parquet(io.BytesIO(data))), rechunk=False)


def read_scores(paths: list[str]) -> pl.DataFrame:
    """The landscape scores of the paths (scores/<source>/*.parquet), with SCORE_COLUMNS, or none."""
    if not paths:
        return NO_SCORES
    frames = _each(paths, lambda data: pl.read_parquet(io.BytesIO(data), columns=SCORE_COLUMNS))
    return pl.concat(frames, rechunk=False)


def read_lengths(paths: list[str]) -> pl.DataFrame:
    """The lengths of the captions of the paths, measured file by file.

    The paths are captions/<model>/<source>/*.parquet; none when there is no path.
    """
    if not paths:
        return NO_LENGTHS
    return pl.concat(_each(paths, _measure_bytes), rechunk=False)


def _measure_bytes(data: bytes) -> pl.DataFrame:
    """The lengths of the captions in the bytes of one caption file."""
    captions = pl.read_parquet(io.BytesIO(data), columns=CAPTION_COLUMNS)
    return caption_lengths(captions.lazy()).collect()


def _json(path: Path) -> dict[str, Any] | None:
    """The JSON file at `path`, or None when there is none."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _write(
    card_dir: Path,
    index: pl.DataFrame,
    *,
    shape: pl.DataFrame,
    scores: pl.DataFrame,
    captioned: set[str] | frozenset[str],
    lengths: pl.DataFrame,
    lfm_lengths: pl.DataFrame,
) -> Path:
    """Write dataset/README.md in `card_dir`: the template filled from the inputs read above."""
    thresholds_file = card_dir / "landscape_thresholds.json"
    thresholds = load_thresholds(thresholds_file) if thresholds_file.exists() else {}
    template = (card_dir / "TEMPLATE.md").read_text(encoding="utf-8")
    text = render(
        index,
        template,
        datetime.now(UTC).date(),
        shape=shape,
        scores=scores,
        thresholds=thresholds,
        captioned=captioned,
        lengths=lengths,
        lfm_lengths=lfm_lengths,
        agreement=_json(card_dir / layout.CAPTION_AGREEMENT),
    )
    target = card_dir / "README.md"
    target.write_text(text, encoding="utf-8")
    return target


def _paths(folder: Path, pattern: str) -> list[str]:
    """The local files of `folder` that match `pattern`, sorted, as strings."""
    return [str(path) for path in sorted(folder.glob(pattern))]


def write_card(root: Path, card_dir: Path) -> Path:
    """Write dataset/README.md from `root`, a local copy of the CARD_FOLDERS laid out as on the Hub.

    The captioned shards are the ones the Gemma caption files cover (a pack covers a range of shards).
    """
    gemma = root / "captions" / layout.GEMMA
    captioned = packs.expand(str(Path(path).relative_to(gemma)) for path in _paths(gemma, "*/*.parquet"))
    return _write(
        card_dir,
        read_index(_paths(root / "index", "*.parquet")),
        shape=read_shape(_paths(root / FLAGS_DIR, "*/*.parquet")),
        scores=read_scores(_paths(root / "scores", "*/*.parquet")),
        captioned=captioned,
        lengths=read_lengths(_paths(gemma, "*/*.parquet")),
        lfm_lengths=read_lengths(_paths(root / "captions" / layout.LFM, "*/*.parquet")),
    )


class CardStructureError(ValueError):
    """A card that leaves the frozen `SKELETON`, or with a table or figure without a legend."""


def _check_structure(text: str) -> None:
    """Raise `CardStructureError` if the card leaves its skeleton, or has a table or figure without legend."""
    snapshot = (CARD_DIR / SKELETON).read_text(encoding="utf-8")
    if found := changes(text, snapshot) + [f"no legend: {line}" for line in missing_legends(text)]:
        raise CardStructureError("\n".join(found))


def main(*, no_upload: bool = False) -> None:
    """Write the dataset card and its STAC Collection, and upload them, unless `no_upload`.

    With PHOTOS_PR set, the card is made from that pull request's files and committed to it.

    Raises:
        CardStructureError: before any upload, with the headings and table rows added (+) or dropped (-),
            and the first line of each table or figure without an intro before it and a caption after it.
    """
    api, _ = hub.connect()
    root = hub.download_folders(CARD_FOLDERS, work_root() / "card", hub.head())
    card = write_card(root, CARD_DIR)
    text = card.read_text(encoding="utf-8")
    _check_structure(text)
    index = pl.scan_parquet(root / "index" / "*.parquet")
    collection = stac.write(index, CARD_DIR, hub.REPO, datetime.now(UTC))
    cff = CARD_DIR / CITATION
    cff.write_text(citation(text), encoding="utf-8")
    if not no_upload:
        adds = [
            (card, "README.md"),
            (cff, CITATION),
            *((CARD_DIR / asset, asset) for asset in ASSETS),
            (collection, stac.PATH),
        ]
        hub.commit(api, adds, [], "Update the dataset card")
