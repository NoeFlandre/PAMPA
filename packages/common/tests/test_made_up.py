from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from pampa_common import countries, made_up


def test_numbers_come_in_frames_up_to_the_count():
    frames = [(file, rows["n"].to_list()) for file, rows in made_up.numbered(5, 2)]
    assert frames == [(0, [0, 1]), (1, [2, 3]), (2, [4])]


def test_each_number_has_a_text_of_its_own():
    texts = pl.DataFrame({"n": range(1000)}).select(a=made_up.text("a"), b=made_up.text("b"))
    assert len({*texts["a"], *texts["b"]}) == 2000
    assert texts["a"][7] == "a 7" + " near river 7, where the fields meet the old forest." * 3
    assert texts["a"].str.len_chars().is_between(150, 200).all()


def test_vectors_are_stored_as_in_the_datasets_and_take_little_room(tmp_path: Path):
    path = tmp_path / "vectors" / "a.parquet"
    keys = pl.DataFrame({"n": range(20_500)}).select(id=pl.col("n").cast(pl.String))
    made_up.write_vectors(keys, path, 1024)
    assert pq.read_metadata(path).row_group(0).num_rows == 20_000
    table = pq.read_table(path)
    assert str(table.schema.field("vector").type).startswith("fixed_size_list<")
    assert str(table.schema.field("vector").type).endswith("halffloat>[1024]")
    assert table["id"].to_pylist() == keys["id"].to_list()
    vectors = table["vector"].combine_chunks().values.to_numpy(zero_copy_only=False).reshape(-1, 1024)
    assert np.allclose(np.linalg.norm(vectors.astype(np.float32), axis=1), 1, atol=0.001)
    assert len(np.unique(vectors[:, :4], axis=0)) == 5 * made_up.REPEATED + 20  # the last page has 20
    assert path.stat().st_size < vectors.nbytes / 10


def test_a_table_is_written_in_a_new_folder(tmp_path: Path):
    rows = pl.DataFrame({"n": [1]})
    for name in ("a", "b"):  # the folder can be there already
        made_up.write(rows, tmp_path / "very" / "new" / f"{name}.parquet")
    assert pl.read_parquet(tmp_path / "very" / "new" / "a.parquet").equals(rows)
    assert made_up.rows_in(tmp_path / "very" / "new" / "a.parquet") == 1


def test_every_place_of_the_made_up_world_is_in_its_country():
    placed = countries.place(
        pl.DataFrame({"lat": [-60.0, 0.0, 80.0], "lon": [-179.0, 0.0, 179.0]}), made_up.world()
    )
    assert placed["country"].to_list() == ["Testland"] * 3
