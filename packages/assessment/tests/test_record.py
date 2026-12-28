"""A run root's ``variant.json``: what the run is, with the defaults of older roots."""

import json
from pathlib import Path

from pampa_assessment import settings
from pampa_assessment.publish.record import RunRecord, write_record

GEMMA = "gemma4-e4b-p2fb4856"


def test_an_old_corpus_root_gets_the_defaults(tmp_path: Path) -> None:
    write_record(tmp_path, {"landuse": "no"})
    record = RunRecord.read(tmp_path)
    assert record == RunRecord(landuse="no")
    assert record.labelling_round == settings.DEFAULT_ROUND
    assert (record.task, record.unit, record.captioner) == ("eunis", "sentence", "")
    assert record.read_revision == settings.SOURCE_DATASET_REVISION
    assert record.prefix == "eunis/sentences/no/lfm25/"


def test_a_photo_root_names_its_folder_and_its_source(tmp_path: Path) -> None:
    written = {
        "landuse": "photos",
        "unit": "photo",
        "captioner": "lfm3_vl",
        "task": "worldcover",
        "folder": "worldcover/photos/lfm3_vl",
        "source_revision": "abc",
    }
    write_record(tmp_path, written)
    assert json.loads((tmp_path / "variant.json").read_text()) == written
    record = RunRecord.read(tmp_path)
    assert (record.unit, record.captioner, record.task) == (
        "photo",
        "lfm3_vl",
        "worldcover",
    )
    assert record.prefix == "worldcover/photos/lfm3_vl/"
    assert record.read_revision == "abc"


def test_the_labelling_round_names_the_landuse_folder(tmp_path: Path) -> None:
    write_record(tmp_path, {"landuse": "yes", "round": GEMMA})
    assert RunRecord.read(tmp_path).prefix == "eunis/sentences/yes/gemma4/"


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    write_record(tmp_path, {"landuse": "yes", "note": "kept by hand"})
    assert RunRecord.read(tmp_path) == RunRecord(landuse="yes")


def test_a_translated_root_records_its_sentences_and_pool_size(
    tmp_path: Path,
) -> None:
    written = {
        "pool": 1234,
        "landuse": "yes",
        "round": GEMMA,
        "task": "worldcover",
        "sentences": "translated",
        "folder": "worldcover/sentences/translated/gemma4",
    }
    write_record(tmp_path, written)
    record = RunRecord.read(tmp_path)
    assert (record.sentences, record.pool) == ("translated", 1234)
    assert record.prefix == "worldcover/sentences/translated/gemma4/"
    assert RunRecord(landuse="yes").sentences == "original"


def test_a_run_is_published_under_its_folder_and_title() -> None:
    record = RunRecord("photos", unit="photo", captioner="gemma4", folder="eunis/photos/gemma4")
    assert record.commit_message == (
        "Publish eunis/photos/gemma4: EUNIS habitats, photo captions: Gemma 4 E4B-it captions"
    )


def test_a_sentence_run_records_its_corpus_revision() -> None:
    assert RunRecord("yes").read_revision == settings.SOURCE_DATASET_REVISION
