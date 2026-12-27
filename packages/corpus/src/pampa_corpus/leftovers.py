"""What v3.0 left out of ``data/``: the texts the splitter left whole, and the edit links before sentences.

v3.0 split text into sentences only in the 85 languages of SaT, and kept the rest whole in ``unlabelled/``
(``status = unsplit``). Of those, v4.0 keeps what adds new places to the corpus:

* ``osm_description`` tags, a few words each, become one sentence each.
* ``website`` pages become their sentences (SaT needs no language), unless they hold no text: GlotLID's
  ``zxx_*`` (no linguistic content) or over ``MOJIBAKE`` of U+FFFD (bytes decoded with the wrong charset).
* Wikipedia and Wikivoyage paragraphs are left out: their places nearly all have sentences from another
  language edition of the same article, and each row's ``url`` is a revision permalink to the text.

A new row's ``language`` is GlotLID's when it is at least ``route.THRESHOLD`` sure and ``data/`` already
has that language; otherwise its page's: the language of most of the page's sure characters, or undetermined.
The labels these texts came with were GlotLID's on whole messy pages or Lingua's on a few words, often wrong.

Wikipedia and Wikivoyage sentences of ``data/`` can start with the section's edit link
(``[ edit ]``, ``[ edit | edit source ]`` in each edition's words): ``edited`` gives them without it.

The new rows and the new texts are labelled in the label repair's rounds (``label.repair``), staged
in its pull request, and joined ``data/`` with it in v4.0 (``repair-assemble``, in git history):

plan   (GPU job) the new rows, the edits and the distinct texts to label, staged under ``repair.LEFTOVERS``
shard  (GPU job) one shard of those texts labelled in one round, staged as the ``*-leftovers`` kinds
"""

from collections.abc import Callable, Collection, Sequence
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.log import say, stage
from pampa_common.text_keys import text_key

from pampa_corpus import hub
from pampa_corpus.build.assemble import hashed
from pampa_corpus.build.release import REPO
from pampa_corpus.label import repair
from pampa_corpus.normalize.languages import UNDETERMINED
from pampa_corpus.normalize.osm import has_letters
from pampa_corpus.translate import models, route
from pampa_corpus.translate.plan import DATA_FILE_DEPTH, Identify

# A bracket padded with spaces at the start of a sentence: how every edition renders its edit link.
EDIT_LINK = r"^\s*\[ [^\[\]]{1,60} \]\s*"
WIKI = ("wikipedia", "wikivoyage")
MOJIBAKE = 0.05  # share of U+FFFD above which a page is undecodable
NO_TEXT = "zxx_"  # GlotLID's labels for content with no language
TRANSLATION = ("text_en", "translation", "translation_language", "translation_flags")

Split = Callable[[list[str]], Sequence[Sequence[str]]]


def without_edit_link(text: pl.Expr) -> pl.Expr:
    """``text`` without the edit link it starts with, if any."""
    return text.str.replace(EDIT_LINK, "")


def edited(rows: pl.LazyFrame) -> pl.LazyFrame:
    """The Wikipedia and Wikivoyage rows that start with an edit link: their ``id``, new ``text``, ``kept``.

    ``kept`` is false when fewer than two letters remain: the row leaves the corpus.
    """
    linked = rows.filter(pl.col("source").is_in(WIKI) & pl.col("text").str.contains(EDIT_LINK))
    stripped = without_edit_link(pl.col("text"))
    return linked.select("id", "source", text=stripped, kept=has_letters(stripped))


def readable(pages: pl.DataFrame) -> pl.DataFrame:
    """The website pages that hold text."""
    mojibake = pl.col("text").str.count_matches("�") / pl.col("text").str.len_chars()
    return pages.filter(~pl.col("language").str.starts_with(NO_TEXT) & (mojibake <= MOJIBAKE))


def sentences(pages: pl.DataFrame, split: Split) -> pl.DataFrame:
    """Each page's sentences, with its fields; a sentence's stable id hashes its page's id and position."""
    pieces = pl.Series("text", [list(s) for s in split(pages["text"].to_list())], dtype=pl.List(pl.String))
    exploded = (
        pages.with_columns(pieces, position=pl.int_ranges(pieces.list.len()))
        .explode("text", "position")
        .with_columns(pl.col("text").str.strip_chars())
        .filter(has_letters(pl.col("text")))
    )
    keys = exploded.select(pl.concat_str(pl.col("id"), pl.col("position").cast(pl.String), separator="\x1f"))
    return exploded.with_columns(page="id", id=hashed(keys.to_series())).drop("position")


def languages(rows: pl.DataFrame, identify: Identify, known: Collection[str]) -> pl.DataFrame:
    """``rows`` with a ``language``: GlotLID's if sure and ``known``, else the page's."""
    labels, probabilities = identify(rows["text"].to_list())
    sure = [
        label if p >= route.THRESHOLD and label in known else None
        for label, p in zip(labels, probabilities, strict=True)
    ]
    labelled = rows.with_columns(sure=pl.Series(sure, dtype=pl.String))
    weight = labelled.drop_nulls("sure").group_by("page", "sure").agg(pl.col("text").str.len_chars().sum())
    page = weight.sort("text", "sure", descending=[True, False]).unique(
        "page", keep="first", maintain_order=True
    )
    return (
        labelled.join(page.select("page", main="sure"), on="page", how="left", maintain_order="left")
        .with_columns(language=pl.coalesce("sure", "main", pl.lit(UNDETERMINED)))
        .drop("sure", "main")
    )


def rows(unsplit: pl.DataFrame, split: Split, identify: Identify, known: Collection[str]) -> pl.DataFrame:
    """The rows of ``data/`` made from v3.0's unsplit rows, in their columns, not yet translated."""
    unknown = set(unsplit["source"].unique()) - {"osm_description", "website", *WIKI}
    if unknown:
        raise ValueError(f"unsplit rows of unknown sources: {sorted(unknown)}")
    descriptions = unsplit.filter(pl.col("source") == "osm_description").with_columns(page="id")
    pages = readable(unsplit.filter(pl.col("source") == "website"))
    made = pl.concat([descriptions, sentences(pages, split)]).select(*unsplit.columns, "page")
    untranslated = [pl.lit(None, unsplit.schema[c]).alias(c) for c in TRANSLATION]
    return languages(made, identify, known).drop("page").with_columns(untranslated)


def texts(new: pl.LazyFrame, edits: pl.LazyFrame) -> pl.LazyFrame:
    """The distinct texts the rounds label: of the new rows, and the new texts of the edits kept."""
    every = pl.concat([new.select("text"), edits.filter("kept").select("text")])
    distinct = every.unique("text", keep="first", maintain_order=True)
    return distinct.with_columns(text_sha256=text_key())


# --- Grid'5000 jobs: the Hub I/O around the functions above ---------------------------------------------

SAT = "segment-any-text/sat-3l-sm"
SAT_REVISION = "137da054051ad9f1eac42025f758db4ac9f22535"  # the upstream sentence datasets' pin
# SaT takes its tokenizer from XLM-R, and would load whichever is online.
XLMR, XLMR_REVISION = "FacebookAI/xlm-roberta-base", hub.Revision("e73636d4f797dec63c3081bb6ed5c7b0bb3f2089")
XLMR_FILES = ["config.json", "sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json"]


def known_languages(files: Collection[str]) -> set[str]:
    """The languages of the ``data/<source>/<language>/`` folders of a release."""
    return {
        Path(f).parts[2] for f in files if f.startswith("data/") and len(Path(f).parts) == DATA_FILE_DEPTH
    }


def plan(pr: int, scratch: Path) -> None:
    """Make the new rows, the edits and the texts to label from the release, and stage them (GPU job)."""
    rev = hub.revision_of(REPO, repair.RELEASE)
    corpus = scratch / "corpus"
    hub.snapshot(REPO, rev, corpus, ["unlabelled/*", *(f"data/{source}/*" for source in WIKI)])
    unlabelled = pl.read_parquet(corpus / "unlabelled" / "*.parquet")
    unsplit = unlabelled.filter(pl.col("status") == "unsplit").drop("status", "failure_reason")
    known = known_languages(hub.list_files(REPO, rev))
    with stage("sentences split and named by language"):
        new = rows(unsplit, _sat(), models.GlotLid().predict, known)
    edits = edited(pl.scan_parquet(corpus / "data" / "*" / "*" / "*.parquet").select("id", "source", "text"))
    out = scratch / "out"
    out.mkdir(parents=True, exist_ok=True)
    parquet.save(out / "rows.parquet", new)
    with stage("texts to label"):
        parquet.save(out / "edits.parquet", edits)
        parquet.save(out / "texts.parquet", texts(new.lazy(), pl.scan_parquet(out / "edits.parquet")))
    staged = {
        f"{repair.LEFTOVERS}/{name}": out / name
        for name in ("rows.parquet", "edits.parquet", "texts.parquet")
    }
    hub.add_to_pr(REPO, pr, staged, "Leftovers: new rows, edit links stripped, texts to label")


def _sat() -> Split:
    import torch
    from wtpsplit import SaT

    tokenizer = hub.snapshot(XLMR, XLMR_REVISION, None, XLMR_FILES, repo_type="model")
    model = SaT(
        SAT,
        tokenizer_name_or_path=tokenizer,
        hub_prefix=None,
        from_pretrained_kwargs={"revision": SAT_REVISION},
    )
    if torch.cuda.is_available():
        model.half().to("cuda")
    return lambda pages: list(model.split(pages))


def shard(key: str, index: int, count: int, pr: int, scratch: Path) -> None:
    """Label one shard of the staged texts in round ``key`` on this node's GPU and stage the results."""
    name = repair.staged_name(repair.LEFTOVER_KINDS[key], index, count)
    staging = hub.Revision(f"refs/pr/{pr}")
    if name in hub.list_files(REPO, staging):
        say(f"{name}: done already")
        return
    hub.snapshot(REPO, staging, scratch, [f"{repair.LEFTOVERS}/texts.parquet"])
    mine = repair.share(pl.scan_parquet(scratch / repair.LEFTOVERS / "texts.parquet"), index, count)
    parquet.save(scratch / "todo.parquet", repair.todo(mine).collect())
    out = scratch / "out" / f"{key}.parquet"
    repair.work_on_gpu(repair.ROUNDS[key], scratch / "todo.parquet", out)
    hub.add_to_pr(REPO, pr, {name: out}, f"Leftovers {key} shard {index}")
