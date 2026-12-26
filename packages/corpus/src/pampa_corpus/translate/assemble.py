"""The translation columns of a table: rows routed as the plan did, joined to their translations by key."""

from pathlib import Path

import polars as pl

from pampa_corpus.translate import route

NEW_COLUMNS = ("text_en", "translation", "translation_language", "translation_flags")
TRANSLATIONS_SCHEMA = {"key": pl.Binary, "text_en": pl.String, "translation_flags": pl.List(pl.String)}


class MissingTranslationError(RuntimeError):
    """A row routed to NLLB has no translation: the plan and the results disagree."""


def translation_columns(
    frame: pl.DataFrame, overrides: pl.DataFrame, translations: pl.DataFrame
) -> pl.DataFrame:
    """The four new columns for ``frame``'s rows, in order."""
    if "status" not in frame.columns:
        # pragma: no mutate start (a null of any type is not UNSPLIT)
        frame = frame.with_columns(status=pl.lit(None, dtype=pl.String))
        # pragma: no mutate end
    routed = route.routed(frame.select(route.COLUMNS).lazy(), overrides.lazy())
    joined = routed.join(translations.lazy(), on="key", how="left", maintain_order="left").collect()
    is_nllb = pl.col("translation") == route.NLLB
    missing = joined.filter(is_nllb & pl.col("text_en").is_null()).height
    if missing:
        raise MissingTranslationError(f"{missing} rows")
    return joined.select(
        text_en=pl.when(pl.col("translation") == route.ORIGINAL).then("text").otherwise("text_en"),
        translation="translation",
        translation_language="translation_language",
        translation_flags=pl.when(is_nllb)
        .then("translation_flags")
        .otherwise(pl.lit([], dtype=pl.List(pl.String))),
    )


def load_translations(paths: list[Path]) -> pl.DataFrame:
    """The translations in ``paths``, one row per key."""
    if not paths:
        return pl.DataFrame(schema=TRANSLATIONS_SCHEMA)
    return pl.concat([pl.read_parquet(p) for p in paths]).unique("key", maintain_order=True)
