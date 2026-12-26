import json

import polars as pl
import pytest

from pampa_corpus.translation_benchmark import config, testsets


def _jsonl(*records):
    return [json.dumps(r) for r in records]


def test_flores_pairs_on_id_and_leaves_out_empty_sources():
    source = _jsonl({"id": 2, "text": "deux"}, {"id": 10, "text": "dix"}, {"id": 1, "text": ""})
    reference = _jsonl({"id": 1, "text": "one"}, {"id": 2, "text": "two"}, {"id": 10, "text": "ten"})
    assert testsets.pair_flores(source, reference) == [("2", "deux", "two"), ("10", "dix", "ten")]


def test_lines_pair_by_position_and_refuse_a_length_mismatch():
    assert testsets.pair_lines(["a", "b"], ["A", "B"]) == [("0", "a", "A"), ("1", "b", "B")]
    with pytest.raises(ValueError, match="shorter"):
        testsets.pair_lines(["a", "b"], ["A"])


def test_tatoeba_puts_english_as_reference_and_keeps_row_numbers():
    lines = [
        "sourceLang\ttargetLang\tsourceString\ttargetString",
        "eng\tfra\tHello\tBonjour",
        "eng\tfra\tEmpty\t",
        "fra\teng\tMerci\tThanks",
    ]
    assert testsets.pair_tatoeba(lines) == [("0", "Bonjour", "Hello"), ("2", "Merci", "Thanks")]


def test_wmt_reads_the_pair_of_its_config():
    rows = [{"de-en": {"de": "Hallo", "en": "Hello"}}]
    assert testsets.pair_wmt(rows, "de") == [("0", "Hallo", "Hello")]


def test_patterns_fetch_each_language_and_english_once():
    assert testsets.patterns("flores_plus_devtest", ["fra_Latn"]) == [
        "devtest/fra_Latn.jsonl",
        "devtest/eng_Latn.jsonl",
    ]
    assert testsets.patterns("tatoeba_xen", ["fra"]) == [
        "data/test/tatoeba-test.fra-eng.tsv",
        "data/test/tatoeba-test.eng-fra.tsv",
    ]
    assert testsets.patterns("wmt22_xen", ["de"]) == ["de-en/*"]


def test_segments_read_every_test_set_of_every_language(tmp_path, monkeypatch):
    languages = pl.DataFrame(
        {"corpus_lang": ["fra_Latn"], "prompt_code": ["fr"], "neural": [True]}
        | {t: ["fra"] if t == "tatoeba_xen" else [None] for t in config.TESTSETS},
        schema_overrides=dict.fromkeys(config.TESTSETS, pl.String),
    )
    monkeypatch.setattr(testsets, "read_languages", lambda: languages)
    folder = tmp_path / "tatoeba_xen" / "data" / "test"
    folder.mkdir(parents=True)
    (folder / "tatoeba-test.eng-fra.tsv").write_text(
        "sourceLang\ttargetLang\tsourceString\ttargetString\neng\tfra\tHi\tSalut\n"
    )
    segments = testsets.segments(tmp_path)
    assert segments.to_dicts() == [
        {
            "benchmark": "tatoeba_xen",
            "corpus_lang": "fra_Latn",
            "bench_lang": "fra",
            "segment_id": "0",
            "source": "Salut",
            "reference": "Hi",
        }
    ]


def test_every_test_set_has_a_pinned_commit():
    for repo, revision in testsets.REPOS.values():
        assert len(revision) == 40, repo
        int(revision, 16)


def test_the_language_table_covers_87_languages_with_codes():
    languages = config.read_languages()
    assert len(languages) == 87
    assert languages["neural"].sum() == 78
    assert languages.filter(pl.col("corpus_lang") == "cmn_Hani")["flores_plus_devtest"].item() == "cmn_Hans"


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_each_reader_reads_its_files(tmp_path):
    _write(tmp_path / "devtest" / "fra_Latn.jsonl", '{"id": 0, "text": "Salut"}\n')
    _write(tmp_path / "devtest" / "eng_Latn.jsonl", '{"id": 0, "text": "Hi"}\n')
    assert testsets.READERS["flores_plus_devtest"](tmp_path, "fra_Latn") == [("0", "Salut", "Hi")]
    _write(tmp_path / "data" / "fra_Latn" / "newstest2019-ref.fra.txt", "Salut\n")
    _write(tmp_path / "data" / "eng_Latn" / "newstest2019-src.eng.txt", "Hi\n")
    assert testsets.READERS["ntrex_128"](tmp_path, "fra_Latn") == [("0", "Salut", "Hi")]
    (tmp_path / "de-en").mkdir()
    pl.DataFrame({"de-en": [{"de": "Hallo", "en": "Hello"}]}).write_parquet(
        tmp_path / "de-en" / "test.parquet"
    )
    assert testsets.READERS["wmt22_xen"](tmp_path, "de") == [("0", "Hallo", "Hello")]


def test_tatoeba_without_an_english_pair_is_an_error(tmp_path):
    (tmp_path / "data" / "test").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="pairs xyz with English"):
        testsets.READERS["tatoeba_xen"](tmp_path, "xyz")


def test_download_fetches_each_test_set_once_at_its_commit(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        testsets.hub, "snapshot", lambda repo, rev, dest, patterns: calls.append((repo, rev, dest, patterns))
    )
    testsets.download(tmp_path)
    assert [(repo, rev) for repo, rev, *_ in calls] == list(testsets.REPOS.values())
    assert calls[0][2] == tmp_path / "flores_plus_devtest"
    assert all(patterns for *_, patterns in calls)  # only the files it needs, never the whole repo
