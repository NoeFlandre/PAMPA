<!-- download -->

| Vectors of the English translations | `$english_path/*` | 42 GB |
<!-- files -->

$english_path/train-*.parquet              English translations, one vector each
<!-- method -->
$step. **Embeddings of the English translations.** The same model embeds the $embedded distinct translations of the sentences that at least one model labelled relevant. `embeddings_en` holds them, keyed by `text_en_sha256`, the SHA-256 of `text_en`. They are sorted by `region` too.
