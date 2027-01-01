# Lost web pages

How the web pages that a release could not read are found again. The other steps are those of [new texts](new-texts.md).

With `pampa-corpus grow --lost`, the addresses that `texts/website/pages` has as `fetch_error` or `unsafe_url` are read too, about 372,000 in
all. Those that are gone are then looked up in [Common Crawl](https://commoncrawl.org), a public archive
([#715](https://github.com/NoeFlandre/PAMPA/issues/715)).

- **Gone** means that the site does not answer or was sold, or that the page is no longer there (404, 410). A site that
  refuses the visitor is not gone, and its pages are not looked up.
- `grow/archive.py` takes the newest copy with a text, from five crawls of 2017 to 2023. The time of the copy is in
  `copies.parquet` of the `--work` folder: the text describes the place at that time.
- `grow/crawls.py` finds the copies in the indexes of the crawls, 300 files of about 1 GB each. A file is read whole when
  many of the addresses are in it, and nothing of it is kept. Otherwise only the parts that can hold them are read.
- It asks once per second, and waits when the archive refuses. The lists of blocks of the crawls take 750 MB.
- It does not work with `--propose` yet: a page read again would be in `texts/website/pages` twice.

`read-lost` does this for all regions at once. It takes days, uploads nothing, and goes on where it stopped when it is run
again. Then `grow --lost` with the same `--work` folder finds the pages of its region there:

```bash
uv run --extra grow pampa-corpus read-lost --work ~/lost
uv run --extra grow pampa-corpus grow --lost --region andorra --work ~/lost
```

Never run two at once: the archive allows one reader. On 30 December 2026 it gave a whole index file in 17 seconds, and refused
3 of 15 small reads of page copies at the first try. Each refusal costs a wait of 5 seconds or more.
