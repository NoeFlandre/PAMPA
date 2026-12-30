"""Split the texts of ``texts/`` into the sentences of ``data/``, and give each its language and its id.

The published rows were made this way, so the same text gives the same rows again (``grow.check``):

- **Web pages.** SaT splits the page. The sentences have the language that GlotLID finds for the page.
- **Wikipedia and Wikivoyage.** SaT splits each section. The language is the edition's. Lines that hold only a
  citation or an edit link (``[ edit ]``) are left out, and an edit link that starts a sentence is removed.

A sentence without two letters is left out. Its place in the document still counts, so the ids of the others
do not depend on it.

``wtpsplit`` is imported when the model loads: it is in the ``grow`` extra only.
"""

from collections.abc import Sequence
from typing import Any, Protocol

import polars as pl
from pampa_common.log import counted, stage

from pampa_corpus import hub, rebuild
from pampa_corpus.build.assemble import row_id
from pampa_corpus.normalize.languages import UNDETERMINED, normalize

SAT_REPO = "segment-any-text/sat-3l-sm"
SAT_REVISION = "137da054051ad9f1eac42025f758db4ac9f22535"  # as for the published sentences
TOKENIZER_REPO = "FacebookAI/xlm-roberta-base"
TOKENIZER_REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"

# The languages SaT was trained on, by their Wikipedia edition.
SAT_LANGUAGES = frozenset((
    "af", "am", "ar", "az", "be", "bg", "bn", "ca", "ceb", "cs", "cy", "da", "de", "el", "en",
    "eo", "es", "et", "eu", "fa", "fi", "fr", "fy", "ga", "gd", "gl", "gu", "ha", "he", "hi",
    "hu", "hy", "id", "ig", "is", "it", "ja", "jv", "ka", "kk", "km", "kn", "ko", "ku", "ky",
    "la", "lt", "lv", "mg", "mk", "ml", "mn", "mr", "ms", "mt", "my", "ne", "nl", "no", "pa",
    "pl", "ps", "pt", "ro", "ru", "si", "sk", "sl", "sq", "sr", "sv", "ta", "te", "tg", "th",
    "tr", "uk", "ur", "uz", "vi", "xh", "yi", "yo", "zh", "zu",
))  # fmt: skip
# Editions of a language that SaT knows under another code, or of one close to it (ADR 0008).
CLOSE_EDITIONS = frozenset((
    "simple", "nn", "zh-yue", "be-tarask", "ckb",  # English, Norwegian, Chinese, Belarusian, Kurdish
    "sh", "hr", "bs", "arz", "azb", "pnb",  # close to Serbian, Arabic, Azerbaijani, Punjabi
))  # fmt: skip
# The GlotLID labels of ``SAT_LANGUAGES``: SaT trained on Norwegian, Kurdish and Chinese as a whole.
_LABELS = {normalize(code, "wikimedia") for code in SAT_LANGUAGES} | {"nno_Latn", "ckb_Arab", "yue_Hani"}
_KNOWN = frozenset(label.partition("_")[0] for label in _LABELS)
SURE = 0.9  # below it, GlotLID's guess of a language that SaT does not know is most often wrong

_ONLY_BRACKETS = r"^\s*(\[[^\[\]]{1,80}\]\s*)+$"
_EDIT_LINK = r"^\s*\[ [^\[\]]{1,60} \]\s*"
_LETTERS = 2

PUBLISHED = ["id", "text", "language", "source", "url"]  # the columns of ``data/`` that a text gives
COLUMNS = [*PUBLISHED, "doc_key"]
# What ``articles`` needs of ``texts/wikipedia/sections``.
SECTION = ["document_id", "project", "language", "revision_id", "section_index", "text"]


class Splitter(Protocol):
    """What splits texts into sentences."""

    def __call__(self, texts: Sequence[str], *, lines: bool) -> list[list[str]]:
        """The sentences of each text. With ``lines``, a sentence also ends where its line does."""
        ...


class Identifier(Protocol):
    """What finds the language of texts (``translate.models.GlotLid``)."""

    def predict(self, texts: Sequence[str]) -> tuple[list[str], list[float]]:
        """The label and the probability of each text."""
        ...


class Sat:
    """SaT, the model that split the published texts, on the graphics card when there is one."""

    def __init__(self) -> None:
        import torch
        from wtpsplit import SaT

        folder = hub.snapshot(
            SAT_REPO, hub.Revision(SAT_REVISION), None, ["config.json", "model.safetensors"], "model"
        )
        tokenizer = hub.snapshot(
            TOKENIZER_REPO,
            hub.Revision(TOKENIZER_REVISION),
            None,
            ["*.json", "sentencepiece.bpe.model"],
            "model",
        )
        self.model: Any = SaT(str(folder), tokenizer_name_or_path=str(tokenizer))
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, texts: Sequence[str], *, lines: bool) -> list[list[str]]:
        """The sentences of each text."""
        found = self.model.split(list(texts), split_on_input_newlines=lines)
        return [list(sentences) for sentences in counted(found, "texts split", total=len(texts))]


def _language(label: str, probability: float) -> str:
    """The language of a web page: GlotLID's, unless it is an unsure guess of a language SaT does not know."""
    return label if label.partition("_")[0] in _KNOWN or probability >= SURE else UNDETERMINED


def _rows(texts: pl.DataFrame) -> pl.DataFrame:
    """The ``COLUMNS`` of each of the ``sentences`` of ``texts``, which are in the order of their document."""
    return (
        texts.explode("text")
        .drop_nulls("text")
        .filter(pl.col("source").eq("website") | ~pl.col("text").str.contains(_ONLY_BRACKETS))
        .with_columns(position=pl.int_range(pl.len()).over("doc_key"))
        .with_columns(
            row_id(),
            text=pl.when(source="website").then("text").otherwise(pl.col("text").str.replace(_EDIT_LINK, "")),
        )
        .filter(pl.col("text").str.count_matches(r"\p{L}") >= _LETTERS)
        .select(COLUMNS)
    )


@stage("web pages split into sentences")
def pages(texts: pl.DataFrame, split: Splitter, identifier: Identifier) -> pl.DataFrame:
    """The rows of web pages, given their ``url`` and their ``text``."""
    contents = texts["text"].to_list()
    languages = [_language(*found) for found in zip(*identifier.predict(contents), strict=True)]
    sentences = [[s.strip() for s in found if s.strip()] for found in split(contents, lines=True)]
    return _rows(
        texts.select(
            "url",
            doc_key="url",
            source=pl.lit("website"),
            language=pl.Series(languages, dtype=pl.String),
            text=pl.Series(sentences, dtype=pl.List(pl.String)),
        )
    )


@stage("articles split into sentences")
def articles(sections: pl.DataFrame, split: Splitter) -> pl.DataFrame:
    """The rows of articles, given their sections (``texts/wikipedia/sections``).

    The editions in a language that SaT does not know, nor a close one, are left out.
    """
    kept = sections.filter(pl.col("language").is_in(SAT_LANGUAGES | CLOSE_EDITIONS)).sort(
        "document_id", "section_index"
    )
    sentences = split(kept["text"].to_list(), lines=False)
    return _rows(
        kept.join(rebuild.permalinks(kept), left_on="document_id", right_on="doc_key", maintain_order="left")
        .with_columns(text=pl.Series(sentences, dtype=pl.List(pl.String)))
        .select(
            "url",
            "text",
            doc_key="document_id",
            source="project",
            language=pl.col("language").map_elements(
                lambda code: normalize(code, "wikimedia"), return_dtype=pl.String
            ),
        )
    )
