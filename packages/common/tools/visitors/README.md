# Visitors: a crowd on an explorer, and one visit a day to the live pages

`live.py` makes one visit to each live page in a real browser: both explorers and the website. The Live workflow runs
it every day (`make live` at the root). `accessible.py` checks that people who use a keyboard or a screen reader can
use a page. The explorers' browser tests and `test_website.py` call it. The rest of this page is about crowds.

`serve.py` serves an explorer on this machine with a stand-in for its GPU model. `crowd.py` sends it many visitors
at once and prints how long each action takes, how much it downloads, and what fails. Only a local explorer can be
measured: the live Spaces share Hugging Face limits with everyone. The downloads leave out the thumbnails, which a
browser asks for only when they come on its screen.

```bash
cd packages/corpus/space   # or packages/photos/space
uv run python ../../common/tools/visitors/serve.py /path/to/explorer --port 7861 &
uv run python ../../common/tools/visitors/crowd.py http://127.0.0.1:7861 --visitors 1 50
```

`/path/to/explorer` is a copy of the dataset's `explorer/` folder. The full Photos one does not fit
in 15 GB of memory. Smaller data works too: keep every row of `counts.parquet` and `means.parquet`, so the map keeps
its size.

Every pull request sends five visitors to the small test data (`space/tests/test_crowd.py`), and a robot visitor
in a real browser (`space/tests/test_browser.py`).

## 50 visitors in 10 seconds, 4 processors, a query encoded in 0.3 s

Worst wait in seconds, before and after the page asked for its map apart and ten visitors were served at a time
(2026-12-26). The visits are the same, and half of the visitors search for something nobody typed before. The Photos
data had a third of the photos and 256 dimensions instead of 1,024, to fit in 15 GB of memory. No action failed.

| Action | Corpus before | Corpus after | Photos before | Photos after |
| --- | --- | --- | --- | --- |
| Search | 19.5 | 2.0 | 20.5 | 0.8 |
| Compare | 30.7 | 3.6 | 37.8 | 1.0 |
| Zoom to a city | 0.9 | 0.4 | 6.9 | 1.0 |
| Click a small cell | 1.1 | 0.0 | 3.8 | 0.0 |
| MB downloaded by a click on a small cell | 15.22 | 0.01 | 14.58 | 0.01 |

On a Space, a query also waits for a ZeroGPU, which no script here can measure.
