# Visitors: a crowd on an explorer, and one visit a day to the live pages

`live.py` makes one visit to each live page in a real browser: both explorers, their tools for AI assistants, and
the website. The Live workflow runs it every day (`make live` at the root). `accessible.py` checks that people who
use a keyboard or a screen reader can use a page. The explorers' browser tests and `test_website.py` call it. The
rest of this page is about crowds.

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

With 50 visitors in 10 seconds on 4 processors, the longest wait was 3.6 s, to compare two places of the Corpus (December
2026). On a Space, a query also waits for a ZeroGPU, which no script here can measure.
