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
Assessment v2.2. `before` and `after` give the same rows, except in the two lines marked below. Several requests ran at
once, so read the times as orders of magnitude. The MB and the requests do not depend on it.

| Question | Time before | Time after | MB before | MB after | File requests before | File requests after |
|---|---:|---:|---:|---:|---:|---:|
| Corpus: relevant sentences of one region, with their shapes | 422 s | 15 s | 5,258 | 2,193 | 3,773 | 519 |
| Corpus: sentences of one country (1) | 44 s | 18 s | 2,821 | 578 | 1,163 | 568 |
| Corpus: English text of one source | 13 s | 4 s | 119 | 91 | 31 | 88 |
| Photos: 100 photos of one country (2) | over 110 s | 8 s | over 984 | 169 | over 74 | 217 |
| Photos: photos that are not 360° panoramas | 47 s | 4 s | 111 | 66 | 19 | 45 |
| Assessment: answers for one group of texts | 47 s | 4 s | 585 | 31 | 20 | 5 |

1. `region` is the OpenStreetMap extract and `country` comes from the borders. For Portugal, 605,167 sentences against
   632,987.
2. Stopped after 110 s, before it had found 100 photos. After, it takes 291 photos from five files, 114 of them with
   their image. The others have a license that does not allow sharing it.

## Why some requests stay slow

- **Labels.** `labels/<model>/decisions.parquet` is in no useful order, so the label of one sentence costs the `id` of
  every sentence, 1.75 GB.
- **Images of one country.** The files of `data/` are sorted by photo, so the 49,671 photos of Portugal are in 17,523 of
  the 23,782 files.
- **Vectors of one place.** `embeddings/` is in no useful order either, so the vectors of one place are spread over
  44 GB.
