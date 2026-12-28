"""The labelling rounds published with the corpus, and the relevant flag of a corpus row.

A round is named from its model slug and its prompt hash, e.g. ``lfm25-dspark-p2fb4856`` (its configuration
is in ``labels/rounds.json``, under that name), and lives in ``labels/<alias>/`` of the dataset, its model's
alias (``pampa_common.layout.MODEL_ALIASES``).

A release before v2.0 carries ``landuse`` inline. From v2.0 the labels live in the current round's sidecar,
so the flag is the round's ``yes`` decision, joined on id: ``corpus`` reads either.
"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common import parquet
from pampa_common.log import counted

from pampa_corpus.build import write
from pampa_corpus.label import prompt


def _round(slug: str) -> str:
    return f"{slug}-p{prompt.PROMPT_SHA256[:7]}"


CURRENT = _round("lfm25-dspark")  # LFM2.5-2.6B with its DSpark draft: the round ``landuse`` reads
GEMMA = _round("gemma4-e4b")  # Gemma 4 E4B-it, the second round
ALIASES = {CURRENT: "lfm25", GEMMA: "gemma4"}
COLUMNS = {name: f"label_{alias}" for name, alias in ALIASES.items()}  # each round's column of ``data/``


def folder(round_name: str) -> str:
    """The round's folder in the dataset, e.g. ``labels/lfm25``."""
    return f"labels/{ALIASES[round_name]}"


def _decisions(release: Path, round_name: str) -> pl.LazyFrame:
    return pl.scan_parquet(release / folder(round_name) / "decisions.parquet")


GROUP_ROWS = 5_000_000  # rows whose labels are looked up at a time


def _labels(release: Path, *, landuse: bool) -> list[pl.LazyFrame]:
    """The columns each round adds, by ``id``: LFM2.5's when ``landuse``, and Gemma's if it is there."""
    decision = pl.col("decision")
    found: list[pl.LazyFrame] = []
    if landuse:
        lfm = _decisions(release, CURRENT)
        found.append(lfm.select("id", landuse=decision == "yes", lfm_failed=~decision.is_in(["yes", "no"])))
    if (release / folder(GEMMA) / "decisions.parquet").is_file():
        found.append(_decisions(release, GEMMA).select("id", gemma="decision"))
    return found


def _groups(files: Sequence[Path]) -> list[list[Path]]:
    """``files``, in order, in groups of about ``GROUP_ROWS`` rows."""
    groups: defaultdict[int, list[Path]] = defaultdict(list)
    before = 0
    for file in files:
        groups[before // GROUP_ROWS].append(file)
        before += pq.read_metadata(file).num_rows
    return list(groups.values())


def _write_labels(files: list[Path], labels: list[pl.LazyFrame], targets: list[Path]) -> None:
    """The ``labels`` of the rows of each of ``files``, row for row, in the matching one of ``targets``."""
    ids = [pl.read_parquet(file, columns=["id"]) for file in files]
    rows = pl.concat(ids)
    for label in labels:
        # Only these rows' labels are kept while the round, 100 million rows, streams past.
        found = label.join(rows.select("id").lazy(), on="id", how="semi").collect(engine="streaming")
        rows = rows.join(found, on="id", how="left", maintain_order="left", validate="m:1")
    targets[0].parent.mkdir(parents=True, exist_ok=True)
    start = 0
    for part, target in zip(ids, targets, strict=True):
        parquet.save(target, rows.slice(start, part.height).drop("id"))
        start += part.height


def beside(files: Sequence[Path], labels: list[pl.LazyFrame], out: Path) -> pl.LazyFrame:
    """The rows of ``files`` with the columns of each of ``labels``, found by ``id`` (null when it lacks it).

    The labels are looked up once, about ``GROUP_ROWS`` rows at a time, into ``out``: one file per file of
    rows, row for row. The queries on the result then read them beside the rows, where joining 100 million
    ids in each query does not fit in 16 GB.
    """
    targets = {file: out / f"{i:05d}.parquet" for i, file in enumerate(files)}
    for group in counted(_groups(files), "groups of files matched with their labels"):
        _write_labels(group, labels, [targets[file] for file in group])
    rows = [pl.scan_parquet(list(files)), pl.scan_parquet(list(targets.values()))]
    return pl.concat(rows, how="horizontal")


def data_files(release: Path) -> list[Path]:
    """The files of ``data/`` in the release downloaded in ``release``."""
    return sorted((release / "data").glob("*/*/*.parquet"))


def corpus(release: Path, scratch: Path) -> pl.LazyFrame:
    """The rows (``data/``) of the release downloaded in ``release``, with LFM2.5's booleans.

    ``landuse``: LFM2.5 said yes; ``lfm_failed``: it gave no usable answer. With the Gemma round in the
    release, ``gemma`` holds its decision: ``yes``, ``no`` or ``failed``. ``scratch`` keeps the labels found
    for each row (``beside``), so it must stay as long as the result is used.
    """
    files = data_files(release)
    data = pl.scan_parquet(files)
    labels = _labels(release, landuse="landuse" not in data.collect_schema().names())
    return beside(files, labels, scratch / "labels") if labels else data


def _with_labels(path: Path, labels: pl.DataFrame) -> None:
    """Rewrite the data file at ``path`` with ``labels`` as its last columns, and as it was otherwise."""
    missing = labels.null_count().row(0, named=True)
    if any(missing.values()):
        raise ValueError(f"{path}: sentences without a decision: {missing}")
    table = pq.read_table(path)
    table = table.select([name for name in table.column_names if name not in labels.columns])
    for column in labels:
        table = table.append_column(column.name, column.to_arrow().cast(pa.string()))
    write.write_table(table, path, row_group_size=pq.read_metadata(path).row_group(0).num_rows)


def label_columns(release: Path, scratch: Path) -> list[Path]:
    """Write each round's decision beside the sentences of ``release``: the columns ``COLUMNS`` of ``data/``.

    The labels stay in each round's ``decisions.parquet``. The columns repeat them, so that a reader needs no
    join. ``scratch`` holds the labels of a few files at a time. Raises ``ValueError`` when a sentence has no
    decision; the files written before it are complete. Returns the files, all rewritten.
    """
    labels = [_decisions(release, name).select("id", **{c: "decision"}) for name, c in COLUMNS.items()]
    files = data_files(release)
    for group in counted(_groups(files), "groups of files given their labels"):
        targets = [scratch / f"{i:05d}.parquet" for i in range(len(group))]
        _write_labels(group, labels, targets)
        for file, target in zip(group, targets, strict=True):
            _with_labels(file, pl.read_parquet(target))
    return files
