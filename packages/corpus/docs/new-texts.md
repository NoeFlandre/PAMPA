# New texts

How the text of a web page or an article becomes rows of `data/`, and how that is checked. The same code will add the
texts of new documents ([#712](https://github.com/NoeFlandre/PAMPA/issues/712)).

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
translation and the labels stay empty until [their jobs](pipeline.md#labels) run.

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
