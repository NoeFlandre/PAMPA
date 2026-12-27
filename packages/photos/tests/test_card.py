import json
import os
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import yaml
from fakes import FakeHub
from pampa_common.skeleton import CardStructureError, changes, missing_legends, skeleton
from tables import card_index
from test_card_landscape import SCORES, THRESHOLDS

from pampa_photos import hub as hub_module
from pampa_photos import layout
from pampa_photos.caption import worker
from pampa_photos.publish import card, stac

INDEX = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "flickr", "mapillary", "kartaview"],
        "photo_id": ["1", "2", "3", "4", "5"],
        "status": ["ok", "http_404", "not_attempted", "no_public_link_mapillary_key", "ok"],
        "bytes": [2000, 0, 0, 0, 4000],
        "license": ["CC BY 2.0", None, "CC BY 2.0", "CC BY 4.0", "CC BY 2.0"],
        "embedded": [True, False, False, False, False],
        "shard": ["flickr/shard-00000.parquet", None, None, None, "kartaview/shard-00001.parquet"],
        "continent": ["Europe", None, None, "Asia", "Africa"],
        "lat": [48.8, 0.0, 0.0, 0.0, -33.9],
        "lon": [2.3, 0.0, 0.0, 0.0, 18.4],
        "captured_at": ["2012-03-04", None, None, None, "2019-11-30T10:00:00"],
    }
)
DAY = date(2026, 1, 1)
# The caption agreement measured by `caption_agreement` and kept beside the template.
AGREEMENT = json.loads((card.CARD_DIR / layout.CAPTION_AGREEMENT).read_text(encoding="utf-8"))
TEMPLATE = (
    "{generated} {index_rows} {stored} {photos} {share} {embedded}\n"
    "{platform_table}\n{status_table}\n- {licenses}\n{license_table}\n"
    "| v9.1 | 2026-01-01 | the newest row | v1.0.0 |\n"
)


def test_totals_count_photos_and_stored_images():
    assert card.totals(INDEX) == {"photos": 5, "stored": 2}


def test_platform_table_shows_only_the_median_size_the_summary_lacks():
    table = card.platform_table(INDEX)
    assert table.startswith("| platform | median size |")
    assert "| flickr | 2 KB |" in table
    assert "| mapillary | n/a |" in table


def test_status_and_license_tables_count_the_rows():
    assert "| ok | 2 |" in card.status_table(INDEX)
    licenses = card.license_table(INDEX)
    assert "| CC BY 2.0 | 2 |" in licenses
    assert "CC BY 4.0" not in licenses


def test_continent_table_counts_the_stored_photos_most_first_then_those_at_sea_then_all():
    index = pl.DataFrame(
        {
            "status": ["ok", "ok", "ok", "ok", "ok", "ok", "ok", "http_404"],
            "continent": ["Asia", "Europe", "Europe", "Africa", None, None, None, "Oceania"],
        }
    )
    assert card.continent_table(index).splitlines()[2:] == [
        "| Europe | 2 |",
        "| Africa | 1 |",
        "| Asia | 1 |",
        "| empty (at sea) | 3 |",
        "| **all** | 7 |",
    ]


def test_continent_table_has_no_sea_row_when_every_photo_has_a_continent():
    assert "at sea" not in card.continent_table(INDEX)


def test_hub_licenses_list_the_stored_photos_licenses_most_common_first_then_other():
    index = pl.DataFrame(
        {
            "status": ["ok", "ok", "ok", "ok", "ok", "ok", "http_404"],
            "license": [
                "cc-by-nc",
                "CC BY-NC 4.0",
                "CC BY-SA 4.0",
                "CC BY-SA 2.0",
                "All Rights Reserved",
                None,
                "GNU FDL",
            ],
        }
    )
    assert card.hub_licenses(index) == "cc-by-nc-4.0\n- cc-by-sa-4.0\n- other"


def test_license_table_counts_each_license_once_whatever_its_spelling():
    spellings = ["CC BY-SA 4.0", "CC BY SA 4.0", "cc-by-sa-4.0", "All Rights Reserved"]
    stored = pl.DataFrame({"status": ["ok"] * 4, "license": spellings})
    table = card.license_table(stored)
    assert "| CC BY-SA 4.0 | 3 |" in table
    assert "| All Rights Reserved | 1 |" in table
    assert "CC BY SA" not in table


def test_license_table_shows_missing_licenses_as_a_dash():
    stored_without_license = pl.DataFrame(
        {
            "status": ["ok"],
            "license": pl.Series([None], dtype=pl.String),
            "platform": ["flickr"],
            "photo_id": ["1"],
            "bytes": [1],
            "url": ["https://a"],
        }
    )
    assert "| n/a | 1 |" in card.license_table(stored_without_license)


def test_landscape_stats_count_the_subset_photos_stored_refused_not_downloaded_and_embedded():
    index = pl.DataFrame(
        {
            "platform": ["inaturalist", "inaturalist", "inaturalist", "inaturalist", "flickr"],
            "photo_id": ["1", "2", "3", "4", "2"],
            "status": ["ok", "not_attempted", "ok", "http_404", "ok"],
            "embedded": [True, False, False, False, False],
        }
    )
    assert card.landscape_stats(index) == {
        "landscape_photos": "4",
        "landscape_stored": "2",
        "landscape_refused": "1",
        "landscape_not_attempted": "1",
        "landscape_embedded": "1",
    }


def test_landscape_stats_are_zero_without_the_subset():
    assert set(card.landscape_stats(INDEX).values()) == {"0"}


def test_render_fills_every_placeholder_from_the_index():
    text = card.render(card.Sources(INDEX), TEMPLATE, date(2026, 11, 13))
    assert text.startswith("2026-11-13 5 2 5 40.0% 1")
    assert "| flickr | 2 KB |" in text
    assert "\n- cc-by-2.0\n- other\n" in text


def test_render_with_an_empty_index_has_no_share():
    empty = INDEX.head(0)
    assert card.render(card.Sources(empty), TEMPLATE, date(2026, 1, 1)).startswith("2026-01-01 0 0 0 0.0%")


def test_read_index_keeps_its_text_columns_as_categories(tmp_path):
    """80 million index rows fit a 15 GB machine only with categories: plain strings take about 14 GB."""
    INDEX.write_parquet(tmp_path / "part-00000.parquet")
    index = card.read_index([str(tmp_path / "part-00000.parquet")])
    assert {name for name, dtype in index.schema.items() if dtype == pl.Categorical} == set(card.INDEX_TEXT)
    assert index.cast(dict.fromkeys(card.INDEX_TEXT, pl.String)).equals(INDEX.select(card.INDEX_COLUMNS))


def test_write_card_reads_every_index_part(tmp_path):
    folder = tmp_path / "hub" / "index"
    folder.mkdir(parents=True)
    INDEX.head(2).write_parquet(folder / "part-00000.parquet")
    INDEX.tail(3).write_parquet(folder / "part-00001.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text(TEMPLATE, encoding="utf-8")
    target = card.write_card(tmp_path / "hub", dataset)
    assert "5 2 5 40.0%" in target.read_text(encoding="utf-8")


def _main(tmp_path, monkeypatch, hub_root, *, publish, frozen=TEMPLATE, template=TEMPLATE):
    """Run `card.main` on a fake Hub whose card folders hold one index part; returns the fake Hub.

    The card is rendered from `template`, and its skeleton frozen from the `frozen` one.
    """
    dataset = tmp_path / "dataset"
    (dataset / "assets").mkdir(parents=True)
    (dataset / "TEMPLATE.md").write_text(template, encoding="utf-8")
    (dataset / card.SKELETON).write_text(
        skeleton(card.render(card.Sources(INDEX), frozen, date(2026, 1, 1))), encoding="utf-8"
    )
    for asset in card.ASSETS:
        (dataset / asset).parent.mkdir(parents=True, exist_ok=True)
        (dataset / asset).write_bytes(b"png")
    hub = FakeHub(hub_root, {})
    downloads = []

    def download_folders(folders, local_dir, revision):
        downloads.append((tuple(folders), revision))
        (local_dir / "index").mkdir(parents=True)
        INDEX.write_parquet(local_dir / "index" / "part-00000.parquet")
        return local_dir

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))
    monkeypatch.setattr(card, "CARD_DIR", dataset)
    monkeypatch.setattr(hub_module, "connect", lambda: (hub, hub))
    monkeypatch.setattr(hub_module, "download_folders", download_folders)
    card.main(publish=publish)
    assert downloads == [(card.CARD_FOLDERS, hub_module.head())]
    assert "5 2 5 40.0%" in (dataset / "README.md").read_text(encoding="utf-8")
    return hub


def test_main_downloads_the_card_folders_once_and_uploads_the_card(tmp_path, monkeypatch, hub_root):
    hub = _main(tmp_path, monkeypatch, hub_root, publish=True)
    message = "Update the dataset card"
    uploads = [
        ("README.md", message),
        (card.CITATION, message),
        *((asset, message) for asset in card.ASSETS),
        (stac.PATH, message),
    ]
    assert hub.uploads == uploads
    cff = (tmp_path / "dataset" / card.CITATION).read_text(encoding="utf-8")
    assert '\nversion: "v9.1"\n' in cff
    assert "\nlicense" not in cff  # each photo keeps its own
    collection = json.loads((tmp_path / "dataset" / stac.PATH).read_text(encoding="utf-8"))
    assert collection["extent"]["spatial"]["bbox"] == [[2.3, -33.9, 18.4, 48.8]]


def test_main_makes_the_card_from_the_files_of_the_pull_request(tmp_path, monkeypatch, hub_root):
    monkeypatch.setenv("PHOTOS_PR", "refs/pr/3")
    _main(tmp_path, monkeypatch, hub_root, publish=True)
    assert hub_module.head() == "refs/pr/3"  # what `_main` checks the card's files are read from


def test_every_figure_the_card_shows_from_the_repo_is_uploaded_with_it():
    for asset in card.ASSETS:
        assert (card.CARD_DIR / asset).is_file()
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    assert "(assets/charts/caption_similarity.png)" in template
    assert "(assets/maps/caption_similarity.png)" in template
    assert set(card.ASSETS) >= {
        "assets/charts/caption_similarity.png",
        "assets/maps/caption_similarity.png",
    }


def test_the_citation_is_at_the_version_of_the_real_cards_newest_row():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    newest = next(line for line in template.splitlines() if line.startswith("| v"))
    assert f'\nversion: "{newest.split(" | ")[0][2:]}"\n' in card.citation(template)


def test_main_without_upload_writes_the_card_only(tmp_path, monkeypatch, hub_root, steps):
    assert _main(tmp_path, monkeypatch, hub_root, publish=False).uploads == []
    assert "STAC Collection: started" in steps()


def test_main_refuses_to_upload_a_card_whose_structure_changed(tmp_path, monkeypatch, hub_root):
    with pytest.raises(CardStructureError, match=r"\+\| platform \|"):
        _main(tmp_path, monkeypatch, hub_root, publish=True, frozen="{generated}\n")


def test_main_refuses_to_upload_a_table_without_a_legend(tmp_path, monkeypatch, hub_root):
    bare = f"{TEMPLATE}\n{{status_table}}\n"
    with pytest.raises(CardStructureError, match=r"no legend: \| status \| photos \|"):
        _main(tmp_path, monkeypatch, hub_root, publish=True, frozen=bare, template=bare)


def test_every_table_and_figure_of_the_card_has_a_legend():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    assert (
        missing_legends(card.render(card.Sources(INDEX, shape=SHAPE, agreement=AGREEMENT), template, DAY))
        == []
    )


def test_the_template_renders_the_frozen_structure_of_the_live_card():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    snapshot = (card.CARD_DIR / card.SKELETON).read_text(encoding="utf-8")
    assert (
        changes(card.render(card.Sources(INDEX, shape=SHAPE, agreement=AGREEMENT), template, DAY), snapshot)
        == []
    )


SHAPE = pl.DataFrame(
    {
        "platform": ["mapillary", "mapillary", "flickr"],
        "edge_score": [2.0, 4.0, None],
        "is_360": [True, False, False],
    }
)


def test_shape_totals_count_checked_candidates_and_flagged():
    assert card.shape_totals(SHAPE) == {
        "shape_checked": "3",
        "shape_candidates": "2",
        "shape_flagged": "1",
        "shape_threshold": "4.00",
    }


def test_shape_table_shows_the_candidates_and_share_the_summary_lacks():
    table = card.shape_table(SHAPE)
    assert table.startswith("| platform | 2:1 candidates | share |")
    assert "| mapillary | 2 | 50.00% |" in table
    assert "| flickr | 0 | 0.00% |" in table


def test_render_fills_the_shape_placeholders():
    text = card.render(
        card.Sources(INDEX, shape=SHAPE), "{shape_checked} {shape_flagged}\n{shape_table}", date(2026, 1, 1)
    )
    assert text.startswith("3 1\n")


def test_write_card_reads_the_shape_flags_beside_the_index(tmp_path):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    (work / "flags" / "mapillary").mkdir(parents=True)
    (work / "flags" / "flickr").mkdir(parents=True)
    INDEX.write_parquet(work / "index" / "part-00000.parquet")
    SHAPE.head(2).write_parquet(work / "flags" / "mapillary" / "shards-00000-00000.parquet")
    SHAPE.tail(1).write_parquet(work / "flags" / "flickr" / "shards-00000-00000.parquet")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{shape_checked} {shape_flagged}", encoding="utf-8")
    assert card.write_card(work, dataset).read_text(encoding="utf-8") == "3 1"


def test_caption_stats_count_the_stored_photos_of_the_captioned_shards():
    stats = card.caption_stats(INDEX, {"flickr/shard-00000.parquet"})
    assert stats["captioned_photos"] == "1"
    assert stats["captioned_shards"] == "1"
    assert "| flickr | 1 | 1 | 100.0% |" in stats["caption_table"]
    assert "| kartaview | 1 | 0 | 0.0% |" in stats["caption_table"]


def test_render_fills_the_caption_placeholders():
    template = "{captioned_photos} of {stored}, {captioned_shards} shards\n{caption_table}"
    text = card.render(
        card.Sources(INDEX, captioned={"kartaview/shard-00001.parquet"}), template, date(2026, 11, 17)
    )
    assert text.startswith("1 of 2, 1 shards")


def test_write_card_counts_the_shards_its_gemma_caption_files_cover(tmp_path):
    (tmp_path / "index").mkdir()
    INDEX.write_parquet(tmp_path / "index" / "part-00000.parquet")
    files = {"gemma4": "flickr/shards-00000-00001.parquet", "lfm3_vl": "kartaview/shard-1.parquet"}
    for model, packed in files.items():
        (tmp_path / "captions" / model / packed).parent.mkdir(parents=True)
        CAPTIONS.write_parquet(tmp_path / "captions" / model / packed)
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{captioned_photos} {captioned_shards}", encoding="utf-8")
    assert card.write_card(tmp_path, dataset).read_text(encoding="utf-8") == "1 2"


CAPTIONS = pl.DataFrame(
    {
        "platform": ["flickr", "flickr", "kartaview"],
        "caption": ["A red barn. Green fields!", "Snow on a hill, e.g. winter.", "A road"],
        "finish_reason": ["stop", "stop", "length"],
        "n_new_tokens": [10, 20, 30],
    }
)


def test_caption_lengths_count_characters_words_and_sentences():
    lengths = card.caption_lengths(CAPTIONS.lazy()).collect()
    assert lengths["chars"].to_list() == [25, 28, 6]
    assert lengths["words"].to_list() == [5, 6, 2]
    assert lengths["sentences"].to_list() == [2, 1, 0]
    assert lengths["cut"].to_list() == [False, False, True]


def test_caption_text_stats_sum_and_average_the_lengths():
    stats = card.caption_text_stats(card.caption_lengths(CAPTIONS.lazy()).collect())
    assert stats["caption_words_total"] == "13"
    assert stats["caption_chars_total"] == "59"
    assert stats["caption_words_range"] == "2 to 6"
    table = stats["caption_length_table"]
    assert table.startswith("| platform | words, mean | characters, mean |")
    assert "| flickr | 5.5 | 26.5 | 1.5 | 15 | 0 |" in table
    assert "| kartaview | 2.0 | 6.0 | 0.0 | 30 | 1 |" in table
    assert "| **all** | 4.3 | 19.7 | 1.0 | 20 | 1 |" in table


def test_caption_text_stats_without_captions_are_zero():
    stats = card.caption_text_stats(card.NO_LENGTHS)
    assert stats["caption_words_total"] == "0"
    assert stats["caption_words_range"] == "n/a"
    assert "| **all** | n/a |" in stats["caption_length_table"]


def test_write_card_reads_the_caption_files_beside_the_index(tmp_path, steps):
    work = tmp_path / "work"
    (work / "index").mkdir(parents=True)
    (work / "captions" / "gemma4" / "flickr").mkdir(parents=True)
    INDEX.write_parquet(work / "index" / "part-00000.parquet")
    CAPTIONS.with_columns(model=pl.lit("m")).write_parquet(
        work / "captions" / "gemma4" / "flickr" / "shard-00000.parquet"
    )
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "TEMPLATE.md").write_text("{caption_words_range} {caption_words_total}", encoding="utf-8")
    assert card.write_card(work, dataset).read_text(encoding="utf-8") == "2 to 6 13"
    assert "caption files measured: started, 1 to do" in steps()


def test_the_card_fills_the_lfm_caption_statistics_from_its_own_captions():
    lfm = card.caption_lengths(CAPTIONS.lazy()).collect()
    index = card_index(license=["x"], lat=[0.0], lon=[0.0])
    text = card.render(
        card.Sources(index, lfm_lengths=lfm), "{lfm_caption_words_total} LFM words", date(2026, 1, 1)
    )
    assert text.startswith("13 LFM words")


def test_the_card_opens_with_the_pipeline_drawing_and_the_explorer_space():
    lines = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8").split("---\n", 2)[2].splitlines()
    top = "\n".join(lines[:12])
    assert "![" in top
    assert f"]({card.HERO})" in top
    assert "(https://huggingface.co/spaces/NoeFlandre/PAMPA-Photos-Explorer)" in top
    assert (card.CARD_DIR / card.HERO).is_file()


def test_the_card_front_matter_opens_with_every_photo_as_its_default_config():
    front = yaml.safe_load((card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8").split("---\n", 2)[1])
    assert front["size_categories"] == ["1M<n<10M"]
    first, *rest = front["configs"]
    assert (first["config_name"], first["default"]) == ("photos", True)
    names = [config["config_name"] for config in rest]
    platforms = rest[: names.index("index")]
    assert names[: len(platforms)] == sorted(names[: len(platforms)])
    # The Hub preview opens on the first folder: Wikimedia, whose images can all be shown.
    assert first["data_files"][0] == "data/wikimedia/*.parquet"
    assert sorted(first["data_files"]) == [config["data_files"] for config in platforms]


def test_the_card_links_the_assessment_and_ends_with_its_citation():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    text = card.render(card.Sources(INDEX, agreement=AGREEMENT), template, DAY)
    assert "(https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment)" in text
    assert "\n## Citation\n\n```bibtex\n@misc{flandre2026pampaphotos," in text
    assert text.rstrip().endswith("}}\n}\n```")
    assert "No{\\'e}" in text


def test_code_names_the_repository_outside_an_image(monkeypatch):
    monkeypatch.delenv("PAMPA_IMAGE", raising=False)
    text = card.render(card.Sources(INDEX), "{code}", date(2026, 1, 1))
    assert text == f"[`packages/photos`]({card.CODE_URL})"


def test_code_names_the_image_a_job_ran_from(monkeypatch):
    image = "cr.hf.co/noeflandre/pampa-photos@sha256:" + "c" * 64
    monkeypatch.setenv("PAMPA_IMAGE", image)
    text = card.render(card.Sources(INDEX), "{code}", date(2026, 1, 1))
    assert text.endswith(f", run from the container image `{image}`")


def test_license_kinds_count_the_private_images_and_the_nc_and_nd_photos():
    index = pl.DataFrame(
        {
            "status": ["ok", "ok", "ok", "ok", "ok", "http_404"],
            "license": [
                "All Rights Reserved",
                " ",
                "CC BY-NC-ND 2.0",
                "CC-BY-NC",
                "CC BY-ND 4.0",
                "CC-BY-NC",
            ],
        }
    )
    assert card.license_kinds(index) == {"private_images": "2", "nc_photos": "2", "nd_photos": "2"}


def test_the_location_table_counts_each_flag_over_the_photos_it_checked():
    flags = pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "mapillary", "mapillary"],
            "bad_location": [True, False, False, None],
            "at_sea": [False, False, True, True],
            "coarse_location": pl.Series([None] * 4, dtype=pl.Boolean),
        }
    )
    table = card.location_table(flags)
    assert "| `coarse_location` | 0 | n/a |" in table
    assert "| `bad_location` | 1 | 33.33% |" in table
    assert "| `at_sea` | 2 | 50.00% |" in table
    assert "not_photo" not in table


def test_the_card_fills_the_location_table_from_the_flags():
    flags = pl.DataFrame({"platform": ["flickr"], "edge_score": [None], "is_360": [False], "at_sea": [True]})
    flags = flags.with_columns(pl.col("edge_score").cast(pl.Float64))
    text = card.render(card.Sources(INDEX, shape=flags), "{location_table}", date(2026, 1, 1))
    assert "| `at_sea` | 1 | 100.00% |" in text


def test_template_names_the_explorer_folder():
    """The Space's sample is a folder of the dataset, so the card says what it is."""
    text = (Path(__file__).parents[1] / "dataset" / "TEMPLATE.md").read_text()
    assert "`explorer/` the sample the" in text


def test_template_points_at_the_inaturalist_copy():
    text = (Path(__file__).parents[1] / "dataset" / "TEMPLATE.md").read_text()
    assert "tree/main/sources/inaturalist)" in text


def test_the_card_says_how_to_have_a_photo_removed():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    assert "To have a photo or its data removed, open a discussion on this repository." in template


def test_the_changelog_lists_every_hub_tag_newest_first():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    changelog = template.split("## Changelog\n", 1)[1].split("\n## ", 1)[0]
    tags = [
        line.split(" | ")[0].removeprefix("| ") for line in changelog.splitlines() if line.startswith("| v")
    ]
    assert tags == ["v4.1.3", "v4.1.2", "v4.1.1", "v4.1", "v4.0", "v3.1", "v3.0", "v2.2", "v2.1", "v2.0"]
    assert template.index("## Changelog") < template.index("## Citation")


def test_the_card_has_considerations_for_using_the_data_before_its_licenses():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    considerations = template.index("## Considerations for using the data")
    assert considerations < template.index("## License")
    section = template[considerations : template.index("## License")]
    for topic in (
        "**Personal information.**",
        "**Uneven coverage.**",
        "**Flagged, not removed.**",
        "**Machine captions.**",
    ):
        assert topic in section
    assert "Some photos show people." not in template  # said once, under Considerations


def test_the_inaturalist_subset_says_how_it_was_preselected_and_embedded():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    section = " ".join(
        template[
            template.index("### iNaturalist landscape subset") : template.index("## How it was built")
        ].split()
    )
    for fact in ("`score_contrast`", "0.04", "1,000 per H3 cell", "240 px", "only platform"):
        assert fact in section


def test_the_caption_settings_table_names_the_revisions_and_budgets_the_captioner_pins():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    assert f"revision `{worker.MODEL_REVISION}`" in template
    assert f"revision `{worker.LFM_REVISION}`" in template
    assert f"{worker.IMAGE_BUDGET} visual tokens per photo |" in template
    assert f"| new tokens | {worker.MAX_NEW_TOKENS:,} |" in template
    assert "4,096-token budget" not in template


SNAPSHOT = Path(__file__).parent / "golden" / "card.md"


def test_the_whole_card_is_unchanged():
    """The real template with every table filled. Rewrite with ``GOLDEN_UPDATE=1`` after a review."""
    lengths = card.caption_lengths(CAPTIONS.lazy()).collect()
    text = card.render(
        card.Sources(
            INDEX,
            shape=SHAPE.with_columns(null_island=pl.Series([True, None, False])),
            scores=SCORES,
            thresholds=THRESHOLDS,
            captioned={"flickr/shard-00000.parquet"},
            lengths=lengths,
            lfm_lengths=lengths.head(2),
            agreement=AGREEMENT,
        ),
        (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8"),
        DAY,
    )
    if os.environ.get("GOLDEN_UPDATE"):
        SNAPSHOT.write_text(text, encoding="utf-8")
    assert text == SNAPSHOT.read_text(encoding="utf-8")


def test_the_citation_names_the_seven_authors_in_order():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    assert "Flandre, No{{\\'e}} Y. and Aniraj, Ananthu and Interdonato, Roberto and " in template
    assert "Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego}}," in template


def test_summary_table_gives_each_platform_its_links_stored_360s_and_caption_words():
    lengths = card.caption_lengths(CAPTIONS.lazy()).collect()
    table = card.summary_table(INDEX, SHAPE, lengths, lengths.head(1))
    assert table.splitlines()[0] == (
        "| platform | links | stored | 360° flagged | words per caption, Gemma (median) "
        "| words per caption, LFM (median) |"
    )
    assert "| flickr | 3 | 1 (33.3%) | 0 | 6 | 5 |" in table
    assert "| mapillary | 1 | 0 (0.0%) | 1 | n/a | n/a |" in table
    assert "| kartaview | 1 | 1 (100.0%) | 0 | 2 | n/a |" in table
    assert table.splitlines()[-1] == "| **all** | 5 | 2 (40.0%) | 1 | 5 | 5 |"


def test_coverage_says_every_stored_photo_has_its_tables_when_it_does():
    assert card.coverage(stored=4, embedded=4, gemma=4, lfm=4) == (
        "Every stored photo has an image embedding and both captions."
    )


def test_coverage_counts_what_is_missing_otherwise():
    assert card.coverage(stored=4, embedded=3, gemma=4, lfm=2) == (
        "Of the 4 stored photos, 3 have an image embedding, 4 a Gemma caption and 2 an LFM caption."
    )


def test_the_assessment_evaluations_of_the_flags_stay_with_the_assessment_results():
    template = (card.CARD_DIR / "TEMPLATE.md").read_text(encoding="utf-8")
    assert "in the Assessment evaluations" not in template
    assert "assessment_flags.json" not in template


def test_the_caption_table_goes_from_the_platform_with_the_most_photos_and_ties_by_name():
    stored = [("flickr", "f/1"), ("kartaview", "k/1"), ("wikimedia", "w/1"), ("wikimedia", "w/2")]
    index = pl.DataFrame(stored, schema=["platform", "shard"], orient="row").with_columns(status=pl.lit("ok"))
    lines = card.caption_stats(index, {"w/1"})["caption_table"].splitlines()
    assert lines[0] == "| platform | stored photos | captioned | share |"
    assert lines[2:] == [
        "| wikimedia | 2 | 1 | 50.0% |",
        "| flickr | 1 | 0 | 0.0% |",
        "| kartaview | 1 | 0 | 0.0% |",
    ]
