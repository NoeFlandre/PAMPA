from pathlib import Path

import polars as pl
import pytest
from pampa_common.failures import CannotRunError

from pampa_corpus.grow import reading, wiki
from pampa_corpus.grow.web import Page


@pytest.fixture
def lists(tmp_path, monkeypatch):
    """Lists of 40 pages and 40 articles, one of each per place, and the addresses asked."""
    asked = []

    class Web:
        def page(self, url: str) -> Page:
            asked.append(url)
            return Page(url, "success", "Un bois.")

    def article(web: Web, url: str) -> wiki.ArticlePage:
        asked.append(url)
        return wiki.ArticlePage(url, "success", None, 1, 2, [])

    monkeypatch.setattr(reading, "Web", Web)
    monkeypatch.setattr(wiki, "read_article", article)
    folder = tmp_path / "listed"
    folder.mkdir()
    for name in reading.FILES:
        urls = [f"https://{name}.org/{place}" for place in range(40)]
        places = [[f"relation/{place}"] for place in range(40)]
        pl.DataFrame({"url": urls, "polygon_ids": places}).write_parquet(folder / f"{name}.parquet")
    return folder, asked


def _urls(out: Path) -> list[str]:
    files = [pl.read_parquet(file, columns=["url"]) for file in out.rglob("*.parquet")]
    return [str(url) for url in pl.concat(files)["url"]]


def test_every_address_is_read_once_over_two_runs(lists, capsys):
    folder, asked = lists
    assert reading.read(folder, sample=None, budget_minutes=1)
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1].endswith("Z everything is read")
    for name in reading.FILES:
        groups = len(list((folder / reading.READ / name).iterdir()))
        assert any(line.endswith(f"Z groups of {name} read: started, {groups} to do") for line in printed)
    assert len(asked) == len(set(asked)) == 80
    assert sorted(_urls(folder / reading.READ)) == sorted(asked)
    del asked[:]
    # The list has grown: only the new address is asked, and the others stay in their files.
    pages = pl.read_parquet(folder / "pages.parquet")
    more = pl.concat([pages, pl.DataFrame({"url": ["https://new.org"], "polygon_ids": [["relation/50"]]})])
    more.write_parquet(folder / "pages.parquet")
    assert reading.read(folder, sample=None, budget_minutes=1)
    assert asked == ["https://new.org"]


def test_an_address_always_goes_to_the_same_file():
    # Another number would send the addresses already read to other files, and read them again.
    assert reading._number("https://pages.org/1") == 78_360_752_087_051


def test_a_run_without_time_starts_no_file(lists, capsys):
    folder, asked = lists
    assert not reading.read(folder, sample=None, budget_minutes=-1)
    assert asked == []
    assert capsys.readouterr().out.endswith("Z time is up: run the same command again to go on\n")


def test_a_run_stops_after_its_minutes(lists, monkeypatch):
    folder, asked = lists
    clock = iter([1000.0])
    monkeypatch.setattr(reading.time, "monotonic", lambda: next(clock, 1000.0 + 2 * 60))
    assert reading.read(folder, sample=None, budget_minutes=2)  # the last second still counts
    assert len(asked) == 80
    later = iter([1000.0])
    monkeypatch.setattr(reading.time, "monotonic", lambda: next(later, 1000.1 + 2 * 60))
    assert not reading.read(folder, sample=None, budget_minutes=2)


def test_a_sample_reads_all_that_its_places_name(lists):
    folder, asked = lists
    assert reading.read(folder, sample=3, budget_minutes=1)
    places = {url.rpartition("/")[2] for url in asked}
    assert places == set(
        sorted((str(i) for i in range(40)), key=lambda i: reading._number(f"relation/{i}"))[:3]
    )
    assert len(asked) == 6


@pytest.mark.parametrize(
    ("reasons", "asked"),
    [([None], 1), (["http_404"], 1), (["http_429", "URLError", None], 3), (["http_500"], 4)],
)
def test_an_article_is_asked_again_while_wikimedia_is_busy(monkeypatch, reasons, asked):
    answers = [wiki.ArticlePage("a", "fetch_error" if why else "success", why) for why in reasons]
    times, pauses, web = [], [], reading.Web()
    monkeypatch.setattr(reading.time, "sleep", pauses.append)
    monkeypatch.setattr(
        wiki, "read_article", lambda *given: times.append(given) or answers[min(len(times), len(answers)) - 1]
    )
    assert reading._article(web, "a") == answers[-1]
    assert times == [(web, "a")] * asked
    assert pauses == [10, 60, 600][: asked - 1]


def test_a_run_stops_when_wikimedia_stays_busy(lists, monkeypatch):
    monkeypatch.setattr(reading.time, "sleep", lambda _: None)
    monkeypatch.setattr(wiki, "read_article", lambda _, url: wiki.ArticlePage(url, "fetch_error", "http_429"))
    with pytest.raises(CannotRunError, match="still busy") as stop:
        reading.read(lists[0], sample=None, budget_minutes=1)
    assert stop.value.do == "Run the same command again later."
    assert not (lists[0] / reading.READ / "articles").exists()
