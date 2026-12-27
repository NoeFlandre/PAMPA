import json

import pytest

from pampa_corpus import next_release

SHA_A = "a" * 40
CARD = "7 sentences were translated into English with NLLB (1,234 distinct texts from 3 source languages)."


def test_translation_summary_takes_the_count_from_the_card_and_the_settings_from_the_code():
    assert next_release.translation_summary(CARD) == {
        "distinct": 1234,
        "model": "facebook/nllb-200-3.3B",
        "revision": next_release.models.NLLB_REVISION,
        "threshold": 0.9,
    }


def test_translation_summary_needs_exactly_one_count():
    with pytest.raises(ValueError, match="unpack"):
        next_release.translation_summary("no translation here")


def test_restore_context_keeps_the_translation_summary(tmp_path):
    card = f"{CARD}\n* [`me/up` @ `aaaaaaa`](https://huggingface.co/datasets/me/up/tree/{SHA_A})\n"
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "README.md").write_text(card)
    next_release.restore_context(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["corpus", "translation.json"]
    summary = next_release.translation_summary(CARD)
    assert (tmp_path / "translation.json").read_text() == json.dumps(summary, indent=2)


def test_fetch_release_takes_the_release_then_its_context(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(next_release.hub, "revision_of", lambda repo, ref: f"{repo}@{ref}")
    monkeypatch.setattr(
        next_release.published,
        "fetch_corpus",
        lambda repo, rev, out, work: calls.append(("corpus", repo, rev, out, work)),
    )
    monkeypatch.setattr(next_release, "restore_context", lambda work: calls.append(("context", work)))
    out, work = tmp_path / "out", tmp_path / "work"
    rev = f"{next_release.REPO}@v9"
    next_release.fetch_release(out, work, "v9")
    assert calls == [("corpus", next_release.REPO, rev, out, work), ("context", work)]
