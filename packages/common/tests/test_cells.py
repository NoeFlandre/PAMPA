import h3
import polars as pl

from pampa_common.cells import with_cells

PARIS, LYON = (48.85, 2.35), (45.76, 4.84)


def test_each_row_gets_the_cell_of_its_place_and_keeps_its_order():
    places = [LYON, PARIS, LYON]
    rows = pl.DataFrame({"id": [3, 1, 2], "lat": [p[0] for p in places], "lon": [p[1] for p in places]})
    found = with_cells(rows, 5)
    assert found["cell"].to_list() == [h3.latlng_to_cell(*place, 5) for place in places]
    assert found.drop("cell").equals(rows)


def test_the_column_of_the_cells_can_be_named():
    rows = pl.DataFrame({"lat": [1.0], "lon": [2.0]})
    assert with_cells(rows, 2, "coarse")["coarse"].to_list() == [h3.latlng_to_cell(1.0, 2.0, 2)]


def test_a_table_without_rows_gets_the_column_too():
    rows = pl.DataFrame(schema={"lat": pl.Float64, "lon": pl.Float64})
    assert with_cells(rows, 2).schema["cell"] == pl.String
