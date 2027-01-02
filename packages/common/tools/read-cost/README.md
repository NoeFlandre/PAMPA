# Read cost: what a question to the datasets downloads

`measure.py` runs the requests of [`requests.md`](requests.md) as a reader with nothing on disk, and prints the time,
the MB downloaded and the number of file requests of each. A proxy on this machine counts what comes in.

```bash
cd packages/common/tools/read-cost
uv run measure.py --only Assessment   # or no --only, which downloads about 13 GB
```

Log in to the Hub first (`hf auth login`). Without a login, the Hub stops a reader after 3,000 file requests in 5
minutes, and one request below needs more than that.

## Results

Measured on 2026-12-27 from a cloud machine with 4 processors and no login, on Corpus v5.3, Photos v4.1.3 and
Assessment v2.2. Several requests ran at once, so read the times as orders of magnitude. The first way that the cards
showed took up to 28 times as long: it is in `requests.md` as `before`.

| Question | Time | MB | File requests |
|---|---:|---:|---:|
| Corpus: relevant sentences of one region, with their shapes | 15 s | 2,193 | 519 |
| Corpus: sentences of one country | 18 s | 578 | 568 |
| Corpus: English text of one source | 4 s | 91 | 88 |
| Photos: 100 photos of one country | 8 s | 169 | 217 |
| Photos: photos that are not 360° panoramas | 4 s | 66 | 45 |
| Assessment: answers for one group of texts | 4 s | 31 | 5 |

Since Corpus v5.4, the two labels are beside each sentence (`label_lfm25`, `label_gemma4`). The relevant sentences of
Portugal, 217,895 rows, cost 580 MB instead of 2,469. A local server that answers like the Hub measured the 580.

## Why some requests stay slow

- **The other fields of a label.** `labels/<model>/decisions.parquet` is in no useful order, so the `failure` of one
  sentence costs the `id` of every sentence, 1.75 GB.
- **Images of one country.** The files of `data/` are sorted by photo, so the 49,671 photos of Portugal are in 17,523 of
  the 23,782 files.
- **Vectors of one place.** Up to v5.4 of the Corpus, `embeddings/` is in no useful order either, so the vectors of one
  place are spread over 44 GB. Later versions are sorted by region.
