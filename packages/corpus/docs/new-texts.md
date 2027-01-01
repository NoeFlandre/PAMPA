# New texts

How the text of a new web page or article becomes rows of `data/`, and how that is checked. One command adds those of
a region ([#712](https://github.com/NoeFlandre/PAMPA/issues/712) says what comes next).

```bash
uv run --extra grow pampa-corpus grow --region andorra --pbf andorra-latest.osm.pbf
```

It uploads nothing. The files that change are in `out/` of the `--work` folder. With `--propose`, it also opens a pull
request of the dataset with them, a draft, and prints the command that lists
[the GPU jobs](grid5000.md#add-rows-to-a-release) to run on it. Only those jobs give the new sentences their labels,
translations and vectors, so do not merge it before. Without `--pbf`, it reads
the extract that the releases are made from. That finds few new addresses, so download a newer one from
[Geofabrik](https://download.geofabrik.de). It needs [osmium](https://osmcode.org/osmium-tool/).

## Finding and reading the web pages

`grow/find.py` takes the `website` and `contact:website` tags of the polygons, as every release does, and keeps the
addresses that `texts/website/pages` does not have. An address that a release tried and could not read is not new. A
polygon of the release keeps its published place.

`grow/web.py` reads each address, as a visitor that says it is a robot:

- It says that it is PAMPA, with the address of this repository. A site can write rules for that name.
- It reads `robots.txt` first, and leaves out what it refuses. When that file cannot be read, the site is left out. When
  there is none, every page is allowed.
- It asks a site once per second, or as slowly as its `Crawl-delay` says. It leaves out a site that wants more than 30
  seconds.
- It asks a busy site again up to three times, when the site says to come back within 30 seconds.
- It never asks an address inside a private network.
- It unpacks a page that the site sends compressed with gzip or deflate, asked or not (`grow/packed.py`). A page
  compressed in another way is a `fetch_error` with the reason `unsupported_content_encoding`.

`grow/page.py` takes the main text with Trafilatura. Of the 64 pages of Andorra that v5.4 could read, 58 could be read
again on 27 December 2026, and 39 of them had at least 90% of the same text. Sites change, so this is not a test.

A page that is someone else's is left out (`grow/foreign.py`): a notice of sale, an empty server, a wait page, or a text
about online gambling, drugs or loans. Old addresses are often bought for these. A site that was broken into and shows
such a text is left out too, even when some of its own text is still there.

What was read is kept in the `--work` folder (`pages.parquet`, `entities.parquet`, `articles.parquet`). A second run asks
only the addresses it lacks. Remove a file to ask its addresses again.

### Pages that the release could not read

With `--lost`, the addresses that `texts/website/pages` has as `fetch_error` or `unsafe_url` are read too, about 372,000 in
all. Those that are gone are then looked up in [Common Crawl](https://commoncrawl.org), a public archive
([#715](https://github.com/NoeFlandre/PAMPA/issues/715)).

- **Gone** means that the site does not answer or was sold, or that the page is no longer there (404, 410). A site that
  refuses the visitor is not gone, and its pages are not looked up.
- `grow/archive.py` takes the newest copy with a text, from five crawls of 2017 to 2023. The time of the copy is in
  `copies.parquet` of the `--work` folder: the text describes the place at that time.
- It asks once per second, and waits when the archive refuses. The lists of blocks of the crawls take 750 MB.
- It does not work with `--propose` yet: a page read again would be in `texts/website/pages` twice.

## Finding and reading the articles

`grow/wiki.py` takes the `wikidata` tag of the polygons. Each entity that no document of the release has is looked up on
Wikidata, which links to its articles on Wikipedia and Wikivoyage, one per language. A polygon without that tag is read
by its `wikipedia` tag. Only the 85 languages below are read.

The `robots.txt` of these sites refuses their API and allows their pages, so `grow/article.py` reads the pages. All of
Wikimedia is asked as one site: six requests at a time, and up to 200 per minute, well below what
its robot policy allows. It cuts a page into the sections of `texts/wikipedia/sections`: the
text under each heading, without tables and notes.

On 27 December 2026, 24 articles of Andorra read again at their published revision gave the same headings as v5.4. The
text of 15 of them differed by a few characters, where Wikipedia now writes its templates in another way.

Not covered, for now:

- **New polygons of a known text.** The rows of a published document keep their `polygon_ids`.
- **Polygons of other regions.** A new document has only the polygons of the extract that was read.
- **New `description` tags.** Their language came from another model.

## The places that the shared rule adds

The next version keeps the same objects for every source ([ADR 0007](adr/0007-same-objects.md)). Two commands list what
that adds over all the extracts, and what must be read for it:

```bash
pampa-corpus gained-scan --out gained/ --part 0/4   # needs osmium, one extract on disk at a time
pampa-corpus gained-list --folder gained/ --revision v5.4 --out listed/
```

`listed/pages.parquet` and `listed/articles.parquet` have one row per address that the release does not have, with the
places that name it. `listed/known.parquet` has the texts of the release that the new places name too. Both commands go on where
they stopped or start again without harm, and upload nothing.

Then two commands read them and make tables of them:

```bash
uv run --extra grow pampa-corpus gained-read --folder listed/ --budget-minutes 100   # as often as it takes
pampa-corpus gained-texts --folder listed/ --out release/
```

`gained-read` follows the rules above. `--sample 1000` reads only what 1,000 places name, always the same ones. It saves
every 100 addresses in `listed/read/`, so copy that folder somewhere safe and run the command again to go on. Never run it
from two addresses at once: the limit of Wikimedia is for all of them together. A run stops when Wikimedia stays busy, and loses nothing.

`gained-texts` writes `texts/added/pages`, `texts/added/articles` and `texts/added/known`. An address without a text is
there too, with the reason. It checks each page again with `grow/foreign.py`, which may have learned to recognise more since
the page was read.

The articles of an entity come from Wikidata's monthly dump of its links (1.9 GB, checked), not from a request per entity
as in `grow`.

## From a text to its sentences

`pampa_corpus.grow.split` does what was done for the published rows, so the same text gives the same rows.

| | Web page | Wikipedia, Wikivoyage |
| --- | --- | --- |
| Split by [SaT](https://huggingface.co/segment-any-text/sat-3l-sm) | the whole page, each line on its own | each section, over its lines |
| Language | GlotLID's, one for the page | the edition's |
| Left out | sentences without two letters | the same, lines of citations (`[1] [2]`), edit links (`[ edit ]`) |
| Id | the source, the address, the sentence's place in the page | the source, the revision, its place in the article |

SaT was trained on 85 languages. A page in another one is split too, but its language is `und_Zzzz` when GlotLID is less than
90% sure. Editions of Wikipedia in other languages are left out ([ADR 0005](adr/0005-unsplit-texts.md)).

The models run on a processor, with the libraries of the `grow` extra: `uv sync --extra grow`.

## From the sentences to `data/`

`grow/add.py` puts the new rows in the files that hold their region, so only a few files change. It reads each file
again once written: without the new rows, it must be the published one, row for row. A language without a file gets one. The
translation and the labels stay empty until [their jobs](grid5000.md#add-rows-to-a-release) run.

## Their texts and their polygons

`grow/tables.py` adds one file to each table of `texts/` that gets rows, and one to `polygons/shapes/` for the polygons
that the release does not have. The published files only get a new number in their name, and the Hub copies them. A column
that the command has no value for is empty, such as the thumbnail of an article. An address that could not be read is not
recorded, so the next run asks it again. `texts/osm/website_links` exists since the rebuild that made it: on an older release
it is left out.

A full rebuild starts from the extracts of the releases. It cannot find a polygon that only a newer extract has: update
those extracts first.

## Checking the split and the new rows

`make grow-check` uses the newest release and Andorra. It uploads nothing, and runs every week.

1. It takes half of the documents out of a copy of `data/`, adds them again, and expects every row as published.
2. It splits the stored texts again and compares the sentences.

```bash
uv run --extra grow pampa-corpus grow-check --revision v5.4 --region andorra
```

In the second part, at least 99.9% of the sentences must have the same id, text and language. The others are known:

- The published sentences were split on a graphics card with half the digits, which rarely moves a cut.
- A web page that was fetched twice can have the sentences of one fetch in `data/` and the text of the other in `texts/`.
- The pages that v4.0 split by another rule are not compared.

Every week, the same workflow also runs `grow` itself on the newest extract of Andorra. It fails when the command
does, and not when a site is down.

## With the real models

The jobs were only rehearsed with small stand-ins for the models. This tries them on the new texts of Andorra, with
today's extract, as the last step of
[Check the real models](https://noeflandre.github.io/PAMPA/common/real-check/), whose `cpu` and `gpu` it uses:

```bash
uv run --extra grow pampa-corpus grow --region andorra --pbf andorra-latest.osm.pbf --propose
```

It opens a draft pull request of the dataset, which cannot be merged. With its number as `PR`, run on Nancy the jobs of
[Add rows to a release](grid5000.md#add-rows-to-a-release), in order, up to the vectors. Then:

```bash
cpu 6:00 "bash ~/pampa-src/scripts/g5k/crosscheck_job.sh refs/pr/$PR"
```

**Pass:** the cross-check finds the same problems as on the published version, but for the numbers of the card and of the
Explorer, which these jobs do not make again. Then close the pull request.
