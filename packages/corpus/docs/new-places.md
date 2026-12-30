# New places

The next version keeps the same objects for every source ([ADR 0007](adr/0007-same-objects.md)). Two commands list what
that adds over all the extracts, and what must be read for it:

```bash
pampa-corpus gained-scan --out gained/ --part 0/4   # needs osmium, one extract on disk at a time
pampa-corpus gained-list --folder gained/ --revision v5.4 --out listed/
```

`listed/pages.parquet` and `listed/articles.parquet` have one row per address that the release does not have, with the
places that name it. `listed/known.parquet` has the texts of the release that the new places name too. Both commands go
on where they stopped or start again without harm, and upload nothing.

Then two commands read them and make tables of them:

```bash
uv run --extra grow pampa-corpus gained-read --folder listed/ --budget-minutes 100   # as often as it takes
pampa-corpus gained-texts --folder listed/ --out release/
```

`gained-read` follows [the same rules](new-texts.md#finding-and-reading-the-web-pages) as `grow`. `--sample 1000` reads
only what 1,000 places name, always the same ones. It saves every 100 addresses in `listed/read/`, so copy that folder
somewhere safe and run the command again to go on. Never run it from two addresses at once: the limit of Wikimedia is
for all of them together. A run stops when Wikimedia stays busy, and loses nothing.

`gained-texts` writes `texts/added/pages`, `texts/added/articles` and `texts/added/known`. An address without a text is
there too, with the reason. It checks each page again with `grow/foreign.py`, which may have learned to recognise more
since the page was read.

Once a pull request of the dataset has these tables, the jobs of [Running on Grid'5000](grid5000.md) do the rest, in
this order: `gained_scan_job.sh`, `split_new_*`, `label_new_*`, `plan_job.sh` and `translate_*`, then `embed_*`. Each
one does only what is empty, so nothing published is computed again. The places of the new rows are not final before a
rebuild.

The split jobs also take the articles of `texts/wikipedia` that no release split: 124,599 in v5.4, about 480,000
sentences ([ADR 0008](adr/0008-close-editions.md)).

The articles of an entity come from Wikidata's monthly dump of its links (1.9 GB, checked), not from a request per
entity as in `grow`.
