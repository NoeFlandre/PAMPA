from dataclasses import replace

import polars as pl

from pampa_corpus.publish import card, citation, stac
from tests.conftest import LABELS


def _context():
    empty = pl.DataFrame()
    return card.Context(
        repo_id="me/data",
        by_source=empty,
        continents=empty,
        partitions=[],
        polygons=0,
        areas=empty,
        code_url="https://github.com/me/code",
        labels=LABELS,
    )


def test_the_citation_names_the_cards_newest_version():
    newest = next(line for line in card.TEMPLATE.read_text().splitlines() if line.startswith("| v"))
    assert newest.startswith(f"| {card.version()} | ")
    assert f'version: "{card.version()}"' in citation.text(_context())


def test_the_citation_lists_the_spdx_licences_without_other():
    text = citation.text(_context())
    assert '  - "ODbL-1.0"\n  - "CC-BY-SA-4.0"\n  - "CC0-1.0"\n  - "CC-BY-2.0"\n' in text
    assert '"other"' not in text


def test_the_citation_adds_cc_by_4_with_the_worldcover_labels(tmp_path):
    ctx = replace(_context(), worldcover=object())
    assert '  - "CC-BY-4.0"' in citation.text(ctx)
    assert citation.write(ctx, tmp_path) == tmp_path / citation.PATH
    assert (tmp_path / citation.PATH).read_text() == citation.text(ctx)


def test_the_citation_says_which_dataset_it_is():
    text = citation.text(_context())
    assert 'url: "https://huggingface.co/datasets/me/data"' in text
    assert f'title: "{card.TITLE}"' in text
    assert f'abstract: "{stac.DESCRIPTION}"' in text
