import polars as pl

from pampa_corpus.normalize.regions import located


def test_the_country_and_continent_come_from_the_coordinates_and_follow_the_region():
    frame = pl.DataFrame({"id": ["a", "b"], "region": ["turkey"] * 2, "lat": [5.0, 50.0], "lon": [5.0, 50.0]})
    out = located(frame)
    assert out.columns == ["id", "region", "country", "continent", "lat", "lon"]
    assert out.select("country", "continent").rows() == [("Testland", "Europe"), (None, None)]
    assert out.select(frame.columns).equals(frame)


def test_the_values_of_an_older_release_are_replaced_and_no_column_is_repeated():
    old = {"region": ["turkey"], "continent": ["asia"], "lat": [5.0], "lon": [5.0], "country": ["Old"]}
    out = located(pl.DataFrame(old))
    assert out.rows() == [("turkey", "Testland", "Europe", 5.0, 5.0)]
