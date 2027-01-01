import numpy as np
import pytest
from conftest import write_sample

from photos_explorer.catalog import Catalog


def test_a_catalog_holds_the_photos_of_its_folder(sample):
    catalog = Catalog(sample)
    assert catalog.photos.height == 4
    assert catalog.revision == "abc"


def test_a_thumbnail_is_webp_bytes(sample):
    assert Catalog(sample).thumb(0)[8:12] == b"WEBP"


def test_vectors_are_float32_for_fast_search(sample):
    assert Catalog(sample).vectors["lfm3_vl"].dtype == np.float32


def test_a_folder_whose_files_disagree_is_refused(tmp_path):
    folder = write_sample(tmp_path / "a")
    write_sample(tmp_path / "b", n=3)
    (tmp_path / "b" / "photos.parquet").replace(folder / "photos.parquet")
    with pytest.raises(ValueError, match="3 photos"):
        Catalog(folder)
