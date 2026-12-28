import numpy as np
import pytest
from conftest import write_sample
from PIL import Image

from photos_explorer.catalog import Catalog


def test_a_catalog_holds_the_photos_of_its_folder(sample):
    catalog = Catalog(sample)
    assert len(catalog) == 4
    assert catalog.revision == "abc"


def test_a_thumbnail_is_webp_bytes(sample):
    assert Catalog(sample).thumb(0)[8:12] == b"WEBP"


def test_a_thumbnail_opens_as_an_image(sample):
    image = Catalog(sample).image(1)
    assert isinstance(image, Image.Image)
    assert image.size == (8, 6)


def test_density_counts_the_photos_of_each_cell(sample):
    assert sum(n for _, n in Catalog(sample).density()) == 4


def test_points_give_lon_lat_and_index(sample):
    assert Catalog(sample).points([2]) == [[151.2, -33.86, 2]]


def test_random_draws_distinct_photos(sample):
    picks = Catalog(sample).random(3, np.random.default_rng(0))
    assert len(set(picks)) == 3
    assert all(0 <= i < 4 for i in picks)


def test_agreement_is_the_cosine_of_the_two_captions(sample):
    # vectors-gemma4 is the identity, vectors-lfm3_vl swaps rows 1 and 2: only rows 0 and 3 agree.
    assert Catalog(sample).agreement.tolist() == [1.0, 0.0, 0.0, 1.0]


def test_vectors_are_float32_for_fast_search(sample):
    assert Catalog(sample).vectors["lfm3_vl"].dtype == np.float32


def test_a_folder_whose_files_disagree_is_refused(tmp_path):
    folder = write_sample(tmp_path / "a")
    write_sample(tmp_path / "b", n=3)
    (tmp_path / "b" / "photos.parquet").replace(folder / "photos.parquet")
    with pytest.raises(ValueError, match="3 photos"):
        Catalog(folder)
