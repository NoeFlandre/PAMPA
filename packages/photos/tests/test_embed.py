import io
import re
import struct
import zlib

import numpy as np
import pyarrow.parquet as pq
import pytest
from fakes import FakeHub
from hypothesis import given, settings
from hypothesis import strategies as st
from pampa_common.layout import read_provenance
from PIL import Image, ImageFile
from tables import photo_table, put

from pampa_photos import caption, embed, landscape_mosaic, shape, shards


def _jpeg(color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(buf, format="JPEG")
    return buf.getvalue()


class FakeEncoder:
    """Returns one vector per image, derived from the image, and records the batch sizes it was given."""

    def __init__(self) -> None:
        self.batches: list[int] = []

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        self.batches.append(len(images))
        return np.stack([np.full(embed.DIM, float(np.asarray(img)[0, 0, 0]) + 1.0) for img in images])


def test_decode_returns_an_rgb_image():
    image = embed.decode(_jpeg())
    assert image.mode == "RGB"
    assert image.size == (8, 6)
    grey = io.BytesIO()
    Image.new("L", (8, 6)).save(grey, format="PNG")
    assert embed.decode(grey.getvalue()).mode == "RGB"


def test_photos_cut_short_are_allowed_when_the_module_loads(monkeypatch):
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", False)
    embed._decode_truncated_photos()
    assert ImageFile.LOAD_TRUNCATED_IMAGES is True


def test_decode_keeps_what_a_truncated_photo_has():
    buf = io.BytesIO()
    Image.effect_noise((64, 64), 64).convert("RGB").save(buf, format="JPEG")
    whole = buf.getvalue()
    image = embed.decode(whole[: len(whole) - 80])
    assert image.mode == "RGB"
    assert image.size == (64, 64)


def test_normalise_gives_unit_rows_and_keeps_a_zero_row_zero():
    out = embed.normalise(np.array([[3.0, 4.0], [0.0, 0.0], [0.03, 0.04]]))
    assert np.allclose(out[2], [0.6, 0.8])
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.allclose(out[1], [0.0, 0.0])


def test_ok_photos_keeps_only_ok_rows_that_have_an_image():
    jpeg = _jpeg()
    table = photo_table(
        [("flickr", "1", "ok", jpeg), ("flickr", "2", "http_404", None), ("flickr", "3", "ok", None)]
    )
    assert embed.ok_photos(table) == [("flickr", "1", jpeg)]


def test_embed_table_has_one_unit_vector_per_stored_image():
    table = photo_table(
        [
            ("flickr", "1", "ok", _jpeg((5, 5, 5))),
            ("flickr", "2", "http_404", None),
            ("kartaview", "9", "ok", _jpeg((90, 0, 0))),
        ]
    )
    out = embed.embed_table(FakeEncoder(), table)
    assert out.schema == embed.SCHEMA
    assert out["photo_id"].to_pylist() == ["1", "9"]
    vectors = np.array(out["vector"].to_pylist())
    assert vectors.shape == (2, embed.DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert read_provenance(out.schema.metadata) == {
        "model": embed.MODEL,
        "model_revision": embed.REVISION,
        "code_commit": "0123abc",
        "normalised": "true",
    }


def test_embed_table_runs_the_encoder_in_batches(monkeypatch):
    monkeypatch.setattr(embed, "BATCH", 2)
    table = photo_table([("flickr", str(i), "ok", _jpeg()) for i in range(5)])
    encoder = FakeEncoder()
    assert embed.embed_table(encoder, table).num_rows == 5
    assert encoder.batches == [2, 2, 1]


def test_embed_table_without_images_is_empty():
    table = photo_table([("flickr", "1", "http_404", None)])
    out = embed.embed_table(FakeEncoder(), table)
    assert out.num_rows == 0
    assert out.schema == embed.SCHEMA


def test_run_embeds_only_the_shards_without_an_embedding_file(tmp_path, hub_root, write_table):
    put(hub_root / "data/mapillary/shard-00000.parquet", photo_table([("mapillary", "1", "ok", _jpeg())]))
    put(hub_root / "data/mapillary/shard-00001.parquet", photo_table([("mapillary", "2", "ok", _jpeg())]))
    put(
        hub_root / "embeddings/mapillary/shard-00001.parquet",
        embed.embed_table(FakeEncoder(), photo_table([("mapillary", "2", "ok", _jpeg())])),
    )
    fake = FakeHub(hub_root)
    count = embed.run(fake, fake, "mapillary", FakeEncoder(), tmp_path)
    assert count == 1
    assert fake.uploads == [("embeddings/mapillary/shard-00000.parquet", "embeddings mapillary")]
    stored = pq.read_table(hub_root / "embeddings/mapillary/shard-00000.parquet")
    assert stored["photo_id"].to_pylist() == ["1"]
    assert not (tmp_path / "embeddings" / "mapillary" / "shard-00000.parquet").exists()


def test_features_are_32_bit_floats_with_or_without_photos():
    photos = [("flickr", "1", _jpeg())]
    assert embed.encode_photos(FakeEncoder(), photos)[1].dtype == np.float32
    assert embed.encode_photos(FakeEncoder(), [])[1].dtype == np.float32


def test_run_takes_the_first_shard_first_and_says_what_it_embedded(tmp_path, hub_root, capsys):
    for n in range(2):
        table = photo_table([("flickr", str(n), "ok", _jpeg())])
        put(hub_root / f"data/flickr/shard-{n:05d}.parquet", table)
    fake = FakeHub(hub_root)
    embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path)
    assert [name for name, _ in fake.uploads] == [
        f"embeddings/flickr/shard-{n:05d}.parquet" for n in range(2)
    ]
    assert "shard-00000.parquet: embedded" in capsys.readouterr().out


def test_main_gives_the_run_its_part_its_budget_in_seconds_and_its_direction(monkeypatch):
    ran = []
    monkeypatch.setattr("pampa_photos.hub.connect", lambda: ("api", "fs"))
    monkeypatch.setattr(embed, "SiglipEncoder", FakeEncoder)
    monkeypatch.setattr(embed, "run", lambda *_, **options: ran.append(options) or 0)
    embed.main(source="flickr")
    embed.main(source="flickr", part=(1, 2), budget_minutes=2, reverse=True)
    assert ran == [
        {"part": (0, 1), "budget_s": None, "reverse": False},
        {"part": (1, 2), "budget_s": 120, "reverse": True},
    ]


def test_run_twice_embeds_nothing_the_second_time(tmp_path, hub_root):
    put(hub_root / "data/flickr/shard-00000.parquet", photo_table([("flickr", "1", "ok", _jpeg())]))
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path) == 1
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path) == 0


def test_main_embeds_with_the_hub_clients(tmp_path, hub_root, monkeypatch, capsys):
    put(hub_root / "data/flickr/shard-00000.parquet", photo_table([("flickr", "7", "ok", _jpeg())]))
    fake = FakeHub(hub_root)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    monkeypatch.setattr("pampa_photos.hub.connect", lambda: (fake, fake))
    monkeypatch.setattr(embed, "SiglipEncoder", FakeEncoder)
    embed.main(source="flickr")
    assert "flickr: 1 shards embedded" in capsys.readouterr().out


def test_in_part_takes_the_shard_number_modulo_the_parts():
    assert [shards.in_part(f"shard-{n:05d}.parquet", (1, 3)) for n in range(4)] == [False, True, False, False]
    assert shards.in_part("shard-00007.parquet", (0, 1))


def test_run_embeds_only_the_shards_of_its_part(tmp_path, hub_root):
    for n in range(4):
        table = photo_table([("flickr", str(n), "ok", _jpeg())])
        put(hub_root / f"data/flickr/shard-{n:05d}.parquet", table)
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, part=(1, 2)) == 2
    names = sorted(name for name, _ in fake.uploads)
    assert names == ["embeddings/flickr/shard-00001.parquet", "embeddings/flickr/shard-00003.parquet"]


def test_run_starts_no_shard_once_the_budget_is_spent(tmp_path, hub_root):
    put(hub_root / "data/flickr/shard-00000.parquet", photo_table([("flickr", "1", "ok", _jpeg())]))
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, budget_s=0) == 0
    assert fake.uploads == []
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, budget_s=3600) == 1


def test_run_reverse_takes_the_last_shard_first(tmp_path, hub_root):
    for n in range(3):
        table = photo_table([("flickr", str(n), "ok", _jpeg())])
        put(hub_root / f"data/flickr/shard-{n:05d}.parquet", table)
    fake = FakeHub(hub_root)
    assert embed.run(fake, fake, "flickr", FakeEncoder(), tmp_path, reverse=True, budget_s=3600) == 3
    assert next(name for name, _ in fake.uploads) == "embeddings/flickr/shard-00002.parquet"


def test_the_image_model_is_pinned_to_a_commit():
    # The embeddings and landscape scores come from this exact revision of the model, not whatever is on main.
    assert re.fullmatch(r"[0-9a-f]{40}", embed.REVISION)


def _bomb() -> bytes:
    """A PNG whose header claims 30,000 x 15,000 pixels, more than PIL agrees to open."""
    buf = io.BytesIO()
    Image.new("RGB", (8, 4)).save(buf, format="PNG")
    png = bytearray(buf.getvalue())
    png[16:24] = struct.pack(">II", 30_000, 15_000)
    png[29:33] = struct.pack(">I", zlib.crc32(png[12:29]))
    return bytes(png)


def _undecodable() -> bytes:
    """A WebP whose header is whole and whose pixels are not."""
    buf = io.BytesIO()
    Image.linear_gradient("L").resize((64, 32)).convert("RGB").save(buf, format="WEBP")
    webp = bytearray(buf.getvalue())
    webp[40:] = b"\xff" * (len(webp) - 40)
    return bytes(webp)


@pytest.mark.parametrize(
    "data",
    [_bomb(), _undecodable(), b"", b"not an image", b"\x89PNG\r\n\x1a\n"],
    ids=["bomb", "undecodable", "empty", "text", "cut"],
)
def test_one_broken_photo_does_not_stop_its_shard(data):
    table = photo_table([("flickr", "1", "ok", data), ("flickr", "2", "ok", _jpeg())])
    assert embed.embed_table(FakeEncoder(), table)["photo_id"].to_pylist() == ["2"]
    assert [(p, i) for p, i, _ in caption.prepare(table)] == [("flickr", "2")]
    assert landscape_mosaic._tile(data) is None
    assert shape.edge_score(data) is None


def test_a_shard_of_broken_photos_has_an_empty_embedding_table():
    encoder = FakeEncoder()
    assert embed.embed_table(encoder, photo_table([("flickr", "1", "ok", _bomb())])).num_rows == 0
    assert encoder.batches == []


def _damaged(data: bytes, cut: int, flips: list[tuple[int, int]]) -> bytes:
    damaged = bytearray(data[: cut % len(data) + 1])
    for at, value in flips:
        damaged[at % len(damaged)] = value
    return bytes(damaged)


@pytest.mark.filterwarnings("ignore")  # PIL warns about odd files and goes on
@settings(deadline=None)
@given(
    st.sampled_from(["JPEG", "PNG", "WEBP", "GIF", "TIFF", "BMP", "PPM"]),
    st.integers(0, 10_000),
    st.lists(st.tuples(st.integers(0, 200), st.integers(0, 255)), max_size=6),
)
def test_any_damaged_image_is_decoded_or_left_out(kind, cut, flips):
    buf = io.BytesIO()
    Image.linear_gradient("L").resize((32, 16)).convert("RGB").save(buf, format=kind)
    data = _damaged(buf.getvalue(), cut, flips)
    image = embed.readable(data)
    assert image is None or image.mode == "RGB"
    assert shape.dimensions(data) is None or min(shape.dimensions(data) or ()) > 0
