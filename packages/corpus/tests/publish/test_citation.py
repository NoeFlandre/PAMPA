from pampa_corpus.publish import card, citation, stac

REPO = "me/data"


def test_the_citation_names_the_cards_newest_version():
    newest = next(line for line in card.TEMPLATE.read_text().splitlines() if line.startswith("| v"))
    assert newest.startswith(f"| {card.version()} | ")
    assert f'version: "{card.version()}"' in citation.text(REPO)


def test_the_citation_lists_the_spdx_licences_without_other():
    licences = ("ODbL-1.0", "CC-BY-SA-4.0", "CC0-1.0", "CC-BY-2.0", "CC-BY-4.0")
    text = citation.text(REPO)
    assert "".join(f'  - "{name}"\n' for name in licences) in text
    assert '"other"' not in text


def test_the_citation_is_written_beside_the_card(tmp_path):
    assert citation.write(REPO, tmp_path) == tmp_path / "CITATION.cff"
    assert (tmp_path / "CITATION.cff").read_text() == citation.text(REPO)


def test_the_citation_says_which_dataset_it_is():
    text = citation.text(REPO)
    assert 'url: "https://huggingface.co/datasets/me/data"' in text
    assert f'title: "{card.TITLE}"' in text
    assert f'abstract: "{stac.DESCRIPTION}"' in text
