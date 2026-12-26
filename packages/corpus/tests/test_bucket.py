from pampa_corpus import bucket as store


def test_the_default_bucket_is_the_translation_s():
    assert store.Bucket().id == store.BUCKET == "NoeFlandre/georeset-translation"
    assert store.Bucket("me/b").id == "me/b"
