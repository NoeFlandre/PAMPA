import contextlib
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
import pytest
import shapely
from pampa_common import worldmap
from typer.testing import CliRunner

from pampa_corpus import cli, geofabrik, hub
from pampa_corpus.publish import geo

PARIS, CAPE_TOWN = (2.35, 48.85), (18.42, -33.92)


def _square(lon: float, lat: float) -> str:
    square = shapely.box(lon - 0.01, lat - 0.01, lon + 0.01, lat + 0.01)
    return str(shapely.to_wkb(square, hex=True, include_srid=False))


def _rows(*polygons: tuple[str, int, tuple[float, float]]) -> bytes:
    """``osmium export -f pg`` lines: hex WKB, type, id, tags."""
    return b"".join(f"{_square(*at)}\t{kind}\t{osm_id}\t{{}}\n".encode() for kind, osm_id, at in polygons)


def _cell(lon: float, lat: float) -> int:
    return int(h3_int.latlng_to_cell(lat, lon, 5))


def test_the_export_is_the_corpus_polygon_selection():
    command = geofabrik.export_command(Path("x.osm.pbf"))
    assert command == [
        "osmium", "export", "x.osm.pbf", "--output-format", "pg", "--config", str(geofabrik.OSMIUM_CONFIG),
        "--geometry-types", "polygon", "--output", "-",
        "--index-type", "sparse_file_array,x.osm.pbf.nodes",
    ]  # fmt: skip
    config = json.loads(Path(command[command.index("--config") + 1]).read_text(encoding="utf-8"))
    assert config["area_tags"] is config["linear_tags"] is True
    assert config["attributes"] == {"type": "@type", "id": "@id"}


def test_chunks_end_at_line_ends():
    stream = io.BytesIO(b"aa\nbbb\ncc\nd")
    assert list(geofabrik.chunks(stream, size=4)) == [b"aa\n", b"bbb\n", b"cc\n", b"d"]


def test_chunks_carry_a_line_longer_than_a_chunk():
    assert list(geofabrik.chunks(io.BytesIO(b"aaaaaa\nb\n"), size=3)) == [b"aaaaaa\nb\n"]


def test_the_map_is_at_the_resolution_of_the_corpus_maps():
    assert geo.CELL_RESOLUTION == 5


def test_parse_gives_each_polygon_its_centroid_cell():
    frame = geofabrik.parse(_rows(("way", 1, PARIS), ("relation", 7, CAPE_TOWN)))
    assert frame.schema == pl.Schema(geofabrik.SCHEMA)
    assert frame.rows() == [("way", 1, _cell(*PARIS)), ("relation", 7, _cell(*CAPE_TOWN))]


def _fake_osmium(monkeypatch, output: bytes, code: int = 0) -> None:
    script = f"import sys; sys.stdout.buffer.write({output!r}); sys.exit({code})"
    monkeypatch.setattr(geofabrik, "export_command", lambda pbf: [sys.executable, "-c", script, str(pbf)])


def test_count_writes_every_polygon(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, _rows(("way", 1, PARIS), ("way", 2, PARIS)))
    out = tmp_path / "cells" / "x.parquet"
    assert geofabrik.count(Path("x.osm.pbf"), out) == 2
    assert pl.read_parquet(out)["osm_id"].to_list() == [1, 2]


def test_count_writes_an_extract_without_polygons(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, b"")
    out = tmp_path / "x.parquet"
    assert geofabrik.count(Path("x.osm.pbf"), out) == 0
    assert pl.read_parquet(out).schema == pl.Schema(geofabrik.SCHEMA)


def test_count_killed_while_writing_leaves_no_file_that_looks_done(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, _rows(("way", 1, PARIS)))

    def half(_frame, path, **_options):
        Path(path).write_bytes(b"PAR1")
        raise KeyboardInterrupt

    monkeypatch.setattr(pl.DataFrame, "write_parquet", half)
    out = tmp_path / "cells" / "x.parquet"
    with pytest.raises(KeyboardInterrupt):
        geofabrik.count(Path("x.osm.pbf"), out)
    assert not out.exists()


def test_count_fails_when_osmium_fails(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, b"", code=3)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        geofabrik.count(Path("x.osm.pbf"), tmp_path / "x.parquet")
    assert (failure.value.returncode, failure.value.cmd[-1]) == (3, "x.osm.pbf")
    assert not (tmp_path / "x.parquet").exists()


@pytest.mark.parametrize("code", [0, 3])
def test_the_places_of_the_nodes_are_deleted_with_the_export(tmp_path, monkeypatch, code):
    _fake_osmium(monkeypatch, b"", code)
    pbf = tmp_path / "x.osm.pbf"
    geofabrik.nodes_file(pbf).write_bytes(b"nodes")
    with contextlib.suppress(subprocess.CalledProcessError):
        list(geofabrik.export(pbf))
    assert not list(tmp_path.iterdir())


def test_stems_share_the_extracts_between_jobs(monkeypatch):
    names = frozenset(
        {"README.md", "extracts.csv", "b-latest.osm.pbf", "a-latest.osm.pbf", "c-latest.osm.pbf"}
    )
    monkeypatch.setattr(
        hub, "revision_of", lambda repo, ref: {(geofabrik.EXTRACTS, "v1.0"): "r"}[(repo, ref)]
    )
    monkeypatch.setattr(hub, "list_files", lambda repo, rev: {(geofabrik.EXTRACTS, "r"): names}[(repo, rev)])
    assert geofabrik.stems() == ["a-latest", "b-latest", "c-latest"]
    assert geofabrik.stems(1, 2) == ["b-latest"]


def test_count_regions_downloads_counts_and_deletes_each_extract(tmp_path, monkeypatch):
    work, out = tmp_path / "work", tmp_path / "cells"
    downloaded = []

    def download(repo, path, rev, dest):
        assert (repo, rev, dest) == (geofabrik.EXTRACTS, "v1.0", work)
        downloaded.append(path)
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_index(**{"new-latest.osm.pbf": b"pbf"}) if path == geofabrik.INDEX else b"pbf")
        return target

    monkeypatch.setattr(hub, "download", download)
    counted = []
    monkeypatch.setattr(geofabrik, "count", lambda pbf, target: counted.append(pbf) or target.touch() or 0)
    out.mkdir()
    (out / "done-latest.parquet").touch()
    geofabrik.count_regions(["done-latest", "new-latest"], out, work)
    assert downloaded == ["extracts.csv", "new-latest.osm.pbf"]
    assert counted == [work / "new-latest.osm.pbf"]
    assert (out / "new-latest.parquet").exists()
    assert not list(work.glob("*.osm.pbf"))


def test_count_regions_refuses_an_extract_that_differs(tmp_path, monkeypatch):
    def download(repo, path, rev, dest):
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_index(**{"x-latest.osm.pbf": b"pbf"}) if path == geofabrik.INDEX else b"changed")
        return target

    monkeypatch.setattr(hub, "download", download)
    monkeypatch.setattr(geofabrik, "count", lambda pbf, target: pytest.fail("counted a file that differs"))
    with pytest.raises(ValueError, match=r"^SHA-256 differs from extracts.csv: x-latest.osm.pbf$"):
        geofabrik.count_regions(["x-latest"], tmp_path / "cells", tmp_path / "work")


def _cells_file(path: Path, *rows: tuple[str, int, tuple[float, float]]) -> Path:
    frame = pl.DataFrame(
        [(kind, osm_id, _cell(*at)) for kind, osm_id, at in rows], schema=geofabrik.SCHEMA, orient="row"
    )
    frame.write_parquet(path)
    return path


@pytest.mark.parametrize("parts", [1, 2, geofabrik.PARTS])
def test_cell_counts_count_an_object_in_two_extracts_once(tmp_path, parts):
    a = _cells_file(tmp_path / "a.parquet", ("way", 1, PARIS), ("relation", 1, PARIS))
    b = _cells_file(tmp_path / "b.parquet", ("way", 1, PARIS), ("way", 2, CAPE_TOWN))
    cells, counts = geofabrik.cell_counts([a, b], parts)
    assert dict(zip(cells.tolist(), counts.tolist(), strict=True)) == {_cell(*PARIS): 2, _cell(*CAPE_TOWN): 1}


def test_the_map_takes_another_label_under_its_key(tmp_path, monkeypatch):
    cells = tmp_path / "cells"
    cells.mkdir()
    _cells_file(cells / "a.parquet", ("way", 1, PARIS))
    drawn = []
    monkeypatch.setattr(worldmap, "save", lambda fig, path: drawn.append(fig) or path)
    assert geofabrik.write_counts(cells, tmp_path / "counts.parquet") == 1
    geofabrik.draw(tmp_path / "counts.parquet", tmp_path / "map.pdf", label="")
    assert drawn[0].axes[1].get_xlabel() == ""


def test_draw_and_the_commands(tmp_path, monkeypatch):
    cells = tmp_path / "cells"
    cells.mkdir()
    _cells_file(cells / "a.parquet", ("way", 1, PARIS), ("way", 2, CAPE_TOWN))
    monkeypatch.setattr(geofabrik, "stems", lambda shard, shards: [f"{shard}/{shards}"])
    counted = []
    monkeypatch.setattr(geofabrik, "count_regions", lambda stems, out, work: counted.append((stems, out)))
    runner = CliRunner()
    result = runner.invoke(cli.app, ["geofabrik-count", "--out", str(cells), "--part", "3/40"])
    assert result.exit_code == 0, result.output
    assert counted == [(["3/40"], cells)]
    png, counts = tmp_path / "map.png", tmp_path / "counts.parquet"
    labels = []
    counts_map = worldmap.counts_map
    monkeypatch.setattr(worldmap, "_land_rings", lambda resolution: [])
    monkeypatch.setattr(worldmap, "counts_map", lambda *a, **k: labels.append(a[3]) or counts_map(*a, **k))
    sent = []
    monkeypatch.setattr(hub, "publish_files", lambda *args: sent.append(args) or "url")
    drawing = ["geofabrik-map", "--folder", str(cells), "--out", str(png), "--counts", str(counts)]
    result = runner.invoke(cli.app, drawing)
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == "2 polygons"
    assert sent == []
    result = runner.invoke(cli.app, [*drawing, "--publish", "--expect", "3"])
    assert (result.exit_code, sent) == (1, [])
    result = runner.invoke(cli.app, [*drawing, "--publish", "--expect", "2"])
    assert result.output.endswith("\n2 polygons\nurl\n")
    message = "Map and counts of the polygons per H3 cell"
    both = {"assets/polygons_map.png": png, "assets/polygons_per_cell.parquet": counts}
    assert sent == [(geofabrik.EXTRACTS, both, message)]
    assert pl.read_parquet(counts)["polygons"].to_list() == [1, 1]
    assert png.read_bytes()[:4] == b"\x89PNG"
    assert labels == ["Polygons per H3 cell (resolution 5). Light grey: land with no polygon."] * 2
    assert np.isfinite(geofabrik.cell_counts(cells.glob("*.parquet"))[1]).all()


def _snapshot(files: dict[str, bytes], calls: list[tuple[str, str, list[str]]]):
    def snapshot(repo, rev, dest, patterns):
        calls.append((repo, rev, patterns))
        dest.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (dest / name).write_bytes(data)
        return dest

    return snapshot


def _index(**files: bytes) -> bytes:
    rows = "".join(f"{name},{hashlib.sha256(data).hexdigest()}\n" for name, data in files.items())
    return f"file,sha256\n{rows}".encode()


def test_fetch_downloads_the_snapshot_and_checks_each_file(tmp_path, monkeypatch):
    calls = []
    pbf = {"a-latest.osm.pbf": b"a", "b-latest.osm.pbf": b"b"}
    monkeypatch.setattr(
        hub, "revision_of", lambda repo, ref: {(geofabrik.EXTRACTS, "v1.0"): "r"}[(repo, ref)]
    )
    monkeypatch.setattr(hub, "snapshot", _snapshot({**pbf, "extracts.csv": _index(**pbf)}, calls))
    assert [p.name for p in geofabrik.fetch(tmp_path)] == list(pbf)
    assert calls == [(geofabrik.EXTRACTS, "r", ["extracts.csv", "*.osm.pbf"])]


def test_fetch_refuses_a_file_that_differs(tmp_path, monkeypatch):
    files = {"a-latest.osm.pbf": b"changed", "extracts.csv": _index(**{"a-latest.osm.pbf": b"a"})}
    calls = []
    monkeypatch.setattr(hub, "revision_of", lambda repo, ref: "r")
    monkeypatch.setattr(hub, "snapshot", _snapshot(files, calls))
    with pytest.raises(ValueError, match=r"^SHA-256 differs from extracts.csv: a-latest.osm.pbf$"):
        geofabrik.fetch(tmp_path, ["a-latest"])
    assert calls[0][2] == ["extracts.csv", "a-latest.osm.pbf"]


def test_the_fetch_command_prints_each_file(tmp_path, monkeypatch):
    monkeypatch.setattr(geofabrik, "fetch", lambda out, stems: [out / f"{s}.osm.pbf" for s in stems])
    result = CliRunner().invoke(cli.app, ["geofabrik-fetch", "--out", str(tmp_path), "--region", "x-latest"])
    assert result.exit_code == 0, result.output
    assert result.output == f"{tmp_path / 'x-latest.osm.pbf'}\n"


ANDORRA_INFO = {
    "file": {"name": "andorra-latest.osm.pbf", "format": "PBF", "compression": "none", "size": 3},
    "header": {
        "boxes": [[1.412368, 42.4276, 1.787481, 42.65717]],
        "with_history": False,
        "option": {
            "generator": "osmium/1.16.0",
            "osmosis_replication_base_url": "https://download.geofabrik.de/europe/andorra-updates",
            "osmosis_replication_sequence_number": "4827",
            "osmosis_replication_timestamp": "2026-06-25T20:21:15Z",
        },
    },
}


def _fake_fileinfo(monkeypatch) -> None:
    script = f"import sys; sys.stdout.write({json.dumps(ANDORRA_INFO)!r})"
    monkeypatch.setattr(geofabrik, "fileinfo_command", lambda pbf: [sys.executable, "-c", script])


def _manifest(manifests: Path, name: str, data: bytes, polygons: int) -> None:
    manifests.mkdir(parents=True, exist_ok=True)
    source = {"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
    manifest = {"source": source, "counts": {"emitted_features": polygons}}
    (manifests / f"{name.removesuffix('.osm.pbf')}.manifest.json").write_text(json.dumps(manifest))


def test_the_fileinfo_command_reads_only_the_header():
    assert geofabrik.fileinfo_command(Path("x.osm.pbf")) == ["osmium", "fileinfo", "--json", "x.osm.pbf"]


def test_header_gives_the_region_date_and_bounding_box(monkeypatch):
    _fake_fileinfo(monkeypatch)
    assert geofabrik.header(Path("andorra-latest.osm.pbf")) == {
        "geofabrik_region": "europe/andorra",
        "continent": "europe",
        "osm_timestamp": "2026-06-25T20:21:15Z",
        "replication_sequence": 4827,
        "bbox_west": 1.412368,
        "bbox_south": 42.4276,
        "bbox_east": 1.787481,
        "bbox_north": 42.65717,
    }


def test_index_has_one_row_per_extract_with_its_polygons(tmp_path, monkeypatch):
    _fake_fileinfo(monkeypatch)
    pbf = tmp_path / "andorra-latest.osm.pbf"
    pbf.write_bytes(b"pbf")
    _manifest(tmp_path / "manifests", pbf.name, b"pbf", 15043)
    index = geofabrik.index([pbf], tmp_path / "manifests")
    assert index.columns == list(geofabrik.INDEX_SCHEMA)
    assert index.row(0, named=True) == {
        "file": "andorra-latest.osm.pbf",
        "geofabrik_region": "europe/andorra",
        "continent": "europe",
        "size_bytes": 3,
        "sha256": hashlib.sha256(b"pbf").hexdigest(),
        "osm_timestamp": "2026-06-25T20:21:15Z",
        "replication_sequence": 4827,
        "bbox_west": 1.412368,
        "bbox_south": 42.4276,
        "bbox_east": 1.787481,
        "bbox_north": 42.65717,
        "polygons": 15043,
    }


def test_index_refuses_an_extract_the_corpus_did_not_read(tmp_path, monkeypatch):
    _fake_fileinfo(monkeypatch)
    pbf = tmp_path / "andorra-latest.osm.pbf"
    pbf.write_bytes(b"changed")
    _manifest(tmp_path / "manifests", pbf.name, b"pbf", 1)
    with pytest.raises(
        ValueError, match=r"^SHA-256 differs from the Corpus manifest: andorra-latest.osm.pbf$"
    ):
        geofabrik.index([pbf], tmp_path / "manifests")


def test_the_index_command_writes_the_csv(tmp_path, monkeypatch):
    _fake_fileinfo(monkeypatch)
    pbfs = tmp_path / "pbf"
    pbfs.mkdir()
    (pbfs / "andorra-latest.osm.pbf").write_bytes(b"pbf")
    _manifest(tmp_path / "manifests", "andorra-latest.osm.pbf", b"pbf", 15043)
    out = tmp_path / "extracts.csv"
    args = [
        "geofabrik-index",
        "--pbf",
        str(pbfs),
        "--manifests",
        str(tmp_path / "manifests"),
        "--out",
        str(out),
    ]
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == "1 extracts"
    lines = out.read_text().splitlines()
    assert lines[0] == ",".join(geofabrik.INDEX_SCHEMA)
    assert lines[1].endswith(",2026-06-25T20:21:15Z,4827,1.412368,42.4276,1.787481,42.65717,15043")


def test_cell_counts_put_an_object_in_one_cell_and_give_the_cells_in_order(tmp_path, steps):
    places = [(float(lon), 10.0) for lon in range(-60, 60, 3)]
    rows = [("way", i, at) for i, at in enumerate(places)]
    a = _cells_file(tmp_path / "a.parquet", *rows)
    b = _cells_file(tmp_path / "b.parquet", ("way", 0, CAPE_TOWN))  # cut at a border: another centroid
    cells, counts = geofabrik.cell_counts([a, b])
    assert counts.sum() == len(places)
    assert cells.tolist() == sorted(cells.tolist())
    assert {"parts of the polygons counted: started, 32 to do"} <= steps()


def test_every_file_that_differs_is_named(tmp_path, monkeypatch, steps):
    _fake_fileinfo(monkeypatch)
    pbfs = [tmp_path / "a-latest.osm.pbf", tmp_path / "b-latest.osm.pbf"]
    for pbf in pbfs:
        pbf.write_bytes(b"changed")
        _manifest(tmp_path / "manifests", pbf.name, b"pbf", 1)
    (tmp_path / "extracts.csv").write_bytes(_index(**{pbf.name: b"pbf" for pbf in pbfs}))
    names = r"a-latest\.osm\.pbf, b-latest\.osm\.pbf$"
    with pytest.raises(ValueError, match=names):
        geofabrik.check(pbfs, tmp_path / "extracts.csv")
    with pytest.raises(ValueError, match=names):
        geofabrik.index(pbfs, tmp_path / "manifests")
    assert {"extracts checked: started, 2 to do", "extracts indexed: started, 2 to do"} <= steps()


def test_header_reads_the_file_it_is_given_and_fails_when_osmium_fails(monkeypatch):
    asked = []
    failing = [sys.executable, "-c", f"print({json.dumps(ANDORRA_INFO)!r}); raise SystemExit(2)"]
    monkeypatch.setattr(geofabrik, "fileinfo_command", lambda pbf: asked.append(pbf) or failing)
    with pytest.raises(subprocess.CalledProcessError):
        geofabrik.header(Path("x.osm.pbf"))
    assert asked == [Path("x.osm.pbf")]


def test_parse_leaves_out_a_polygon_without_a_shape():
    empty = shapely.to_wkb(shapely.Polygon(), hex=True)
    broken = "".join(f"{wkb}\tway\t{i}\t{{}}\n" for i, wkb in enumerate([empty, "", "0103", "zz"], start=2))
    frame = geofabrik.parse(_rows(("way", 1, PARIS)) + broken.encode())
    assert frame.rows() == [("way", 1, _cell(*PARIS))]
