import subprocess
from pathlib import Path

import pytest
from fake_hub import serve

from pampa_common import pages
from pampa_common.pages import Page, Source, hub, repository, sources

CODE = "https://github.com/NoeFlandre/PAMPA"
CARD = "https://huggingface.co/datasets/me/data"


def checkout(root: Path) -> None:
    for file in [
        "README.md",
        "docs/index.html",
        "docs/assets/map.svg",
        "figures/README.md",
        "packages/corpus/README.md",
        "packages/corpus/docs/adr/0001-hub.md",
        "packages/corpus/src/templates/card.md",
        "packages/corpus/tests/data/README.md",
        ".github/PULL_REQUEST_TEMPLATE.md",
    ]:
        (root / file).parent.mkdir(parents=True, exist_ok=True)
        (root / file).write_text(f"é {file}", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    (root / "untracked.md").write_text("not in the repository", encoding="utf-8")


def test_the_repository_gives_the_pages_readers_open_and_not_the_templates(tmp_path: Path) -> None:
    checkout(tmp_path)
    source = repository(tmp_path)
    assert source.url == CODE
    assert "packages/corpus/src/templates/card.md" in source.files
    assert "untracked.md" not in source.files
    assert "" not in source.files
    assert source.pages == (
        Page(f"{CODE}/blob/main/README.md", "é README.md"),
        Page("https://noeflandre.github.io/PAMPA/", "é docs/index.html"),
        Page(f"{CODE}/blob/main/figures/README.md", "é figures/README.md"),
        Page(f"{CODE}/blob/main/packages/corpus/README.md", "é packages/corpus/README.md"),
        Page(
            f"{CODE}/blob/main/packages/corpus/docs/adr/0001-hub.md", "é packages/corpus/docs/adr/0001-hub.md"
        ),
    )


def test_a_folder_that_git_does_not_know_is_an_error_and_not_an_empty_repository(tmp_path: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        repository(tmp_path)


def test_a_hub_repository_gives_its_card_and_the_readme_of_its_folders(monkeypatch) -> None:
    with serve(monkeypatch) as fake:
        fake.publish(
            "me/data",
            {file: f"é {file}".encode() for file in ["README.md", "data/a.parquet", "texts/README.md"]},
        )
        source = hub("me/data", "dataset")
        commit = fake.repos["datasets/me/data"].refs["main"]
    assert all(f"/{commit}" in path for route, path in fake.requests if route != "info")  # one commit
    assert source.url == CARD
    assert source.files == {"README.md", "data/a.parquet", "texts/README.md"}
    assert source.pages == (
        Page(f"{CARD}/blob/main/README.md", "é README.md"),
        Page(f"{CARD}/blob/main/texts/README.md", "é texts/README.md"),
    )


def test_a_space_is_read_as_a_space(monkeypatch) -> None:
    with serve(monkeypatch) as fake:
        fake.publish("me/space", {"README.md": b"# Space"}, "spaces")
        source = hub("me/space", "space")
    assert source.pages == (Page("https://huggingface.co/spaces/me/space/blob/main/README.md", "# Space"),)


def test_a_source_knows_which_files_and_folders_of_main_exist() -> None:
    source = Source(CARD, frozenset({"README.md", "data/a b.parquet"}), ())
    for held in ["blob/main/README.md", "tree/main/data", "tree/main/data/", "tree/main", "tree/main/"]:
        assert source.holds(f"{CARD}/{held}") is True
    assert source.holds(f"{CARD}/resolve/main/data/a%20b.parquet?download=true#top") is True
    assert source.holds(f"{CARD}/raw/main/gone.md") is False
    assert source.holds(f"{CARD}/tree/main/dat") is False


def test_a_source_does_not_judge_other_addresses() -> None:
    source = Source(CARD, frozenset({"README.md"}), ())
    for other in [CARD, f"{CARD}/tree/v1.0/data", f"{CARD}/tree/main2/data", f"{CARD}-2/tree/main/data"]:
        assert source.holds(other) is None


def test_the_sources_are_the_repository_then_the_hub(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(pages, "repository", lambda root: root)
    monkeypatch.setattr(pages, "hub", lambda repo, kind: (repo, kind))
    assert sources(tmp_path) == [tmp_path, *pages.HUB_REPOS]
