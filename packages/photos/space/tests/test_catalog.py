import numpy as np
import pytest
from conftest import write_sample

from photos_explorer.catalog import MODELS, Catalog


def test_a_catalog_holds_the_photos_of_its_folder(sample):
    catalog = Catalog(sample)
    assert catalog.photos.height == 4
    assert catalog.revision == "abc"


def test_a_thumbnail_is_webp_bytes(sample):
    assert Catalog(sample).thumb(0)[8:12] == b"WEBP"


def test_the_two_captions_of_a_photo_follow_each_other(sample):
    # vectors-gemma4 is the identity, vectors-lfm3_vl swaps rows 1 and 2.
    captions = Catalog(sample).captions
    assert captions.dtype == np.float32
    assert captions.argmax(axis=1).tolist() == [0, 0, 1, 2, 2, 1, 3, 3]


@pytest.mark.parametrize("chunk", [1, 3, 4, 100])
def test_caption_vectors_are_unit_whatever_the_rows_read_at_once(sample, monkeypatch, chunk):
    monkeypatch.setattr("photos_explorer.catalog.CHUNK", chunk)
    files = [np.random.default_rng(seed).normal(size=(4, 8)).astype(np.float16) for seed in (0, 1)]
    for model, file in zip(MODELS, files, strict=True):
        np.save(sample / f"vectors-{model}.npy", file)
    both = np.stack(files, axis=1).reshape(-1, 8).astype(np.float32)
    expected = both / np.linalg.norm(both, axis=1, keepdims=True)
    assert np.array_equal(Catalog(sample).captions, expected)


def test_a_caption_without_a_vector_stays_at_zero(sample):
    np.save(sample / "vectors-gemma4.npy", np.zeros((4, 4), dtype=np.float16))
    assert not Catalog(sample).captions[::2].any()


def test_a_folder_whose_files_disagree_is_refused(tmp_path):
    folder = write_sample(tmp_path / "a")
    write_sample(tmp_path / "b", n=3)
    (tmp_path / "b" / "photos.parquet").replace(folder / "photos.parquet")
    with pytest.raises(ValueError, match="3 photos"):
        Catalog(folder)
