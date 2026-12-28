"""``pampa_common.citation``: the CITATION.cff each PAMPA dataset keeps at its root."""

import re

from pampa_common import citation


def make() -> str:
    return citation.dataset_cff(
        repo_id="owner/PAMPA-Corpus",
        title="PAMPA Corpus",
        abstract="Sentences linked to OpenStreetMap polygons.",
        version="v4.1",
        licenses=["ODbL-1.0", "CC-BY-SA-4.0"],
        keywords=["OpenStreetMap", "land use"],
    )


def test_the_authors_follow_the_preprint_order_with_diego_marcos_last():
    assert re.findall(r'family-names: "(.+)"', make()) == [
        "Flandre",
        "Aniraj",
        "Interdonato",
        "Riffaud de Turckheim",
        "Beery",
        "Lobry",
        "Marcos",
    ]


def test_each_author_carries_their_affiliation():
    text = make()
    assert (
        '  - family-names: "Marcos"\n    given-names: "Diego"\n'
        '    affiliation: "EVERGREEN, Inria, Univ. Montpellier, France"\n' in text
    )
    assert 'affiliation: "CIRAD, UMR TETIS, Montpellier, France"' in text
    assert 'affiliation: "MIT CSAIL, Cambridge, MA, USA"' in text
    assert 'affiliation: "Université Paris Cité, LIPADE, Paris, France"' in text


def test_one_licence_is_a_string():
    one = citation.dataset_cff(
        repo_id="o/r", title="t", abstract="a", version="v1", licenses=["CC-BY-4.0"], keywords=[]
    )
    assert '\nlicense: "CC-BY-4.0"\n' in one


def test_no_licence_leaves_the_field_out_for_rows_that_keep_their_own():
    none = citation.dataset_cff(
        repo_id="o/r", title="t", abstract="a", version="v1", licenses=[], keywords=[]
    )
    assert "license" not in none


def test_text_is_quoted_so_colons_stay_text():
    one = citation.dataset_cff(
        repo_id="o/r", title="A: b", abstract='say "x"', version="v1", licenses=["MIT"], keywords=["k: v"]
    )
    assert '\ntitle: "A: b"\n' in one
    assert '\nabstract: "say \\"x\\""\n' in one
    assert '\n  - "k: v"\n' in one


def test_the_whole_file_reads_as_the_hub_shows_it():
    text = make()
    before, after = text.split("authors:\n")
    assert before == (
        "cff-version: 1.2.0\n"
        'message: "If you use this dataset, please cite it as below."\n'
        "type: dataset\n"
        'title: "PAMPA Corpus"\n'
        'abstract: "Sentences linked to OpenStreetMap polygons."\n'
    )
    assert after[after.index("url:") :] == (
        'url: "https://huggingface.co/datasets/owner/PAMPA-Corpus"\n'
        'repository-artifact: "https://huggingface.co/datasets/owner/PAMPA-Corpus"\n'
        'repository-code: "https://github.com/NoeFlandre/PAMPA"\n'
        'version: "v4.1"\n'
        'license:\n  - "ODbL-1.0"\n  - "CC-BY-SA-4.0"\n'
        'keywords:\n  - "OpenStreetMap"\n  - "land use"\n'
    )
