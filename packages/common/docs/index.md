# pampa-common

The code and tooling that the PAMPA packages share, written once and used, as a path dependency, by
[`packages/corpus`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus),
[`packages/assessment`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/assessment) and
[`packages/photos`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos).

- **The Hub**, with the `[hub]` extra: `hub`, the one door to the Hugging Face Hub
  ([decision](adr/0001-one-door-to-the-hub.md)).
- **Tables**, with the `[parquet]` extra: `parquet`, the one way to write a Parquet file, which says
  [what made it](vocabulary.md#what-made-a-table). `contracts`: the common rules of what a table must hold before it
  is sent, to which each package adds its own.
- **Runtime**, stdlib only, so the jobs' images gain no dependency: `retry` (the Hub retry policy), `files` (write a
  file whole or not at all), `made_by` (the code, the command and the inputs of what a process writes), `log` (the
  jobs' [progress lines](development.md#saying-where-a-long-step-is) and log folder), `pinned` (files from outside the Hub, checked by SHA-256), `dispatch` (the
  [Grid'5000 launcher](dispatch.md), see also [Grid'5000 jobs](abaca.md)), `marks` (the pass marks of the
  [checks of the real models](real-check.md)), `stac` and
  `citation` (each dataset's STAC Collection and `CITATION.cff`), `front_matter` (each card's YAML header), `tables` (the
  one description of each dataset's tables), `card` (the tables of the three dataset cards, the version they describe and the image the job ran from), `rows` (table rows as typed dictionaries), `skeleton` (a card's frozen structure), `layout` (the shard
  file names and footer metadata of the [column vocabulary](vocabulary.md)), `digest` (the SHA-256 of a text that keys
  texts, prompts and vectors) and `cli` (the option parsers the command lines share).
- **Places and maps**, with the `[places]` and `[maps]` extras: `countries` (the country and continent of a point),
  `world` (land, projection, H3 cells), `cells` (the H3 cell of each row of a table) and `worldmap` (the look of every
  static map).
- **Vectors**: `harrier` (the model that embeds every text, its revision and its instruction) and `vectors` (vectors of
  length one, their column in a table, and averages by group of more vectors than the memory holds).
- **Development checks**: `columns` (the code reads only columns that exist), `doc_names` (the docs name only what
  exists), with the `[tools]` extra `crap`, `mutation`, `card_check`, `inputs`, `next_steps`, `page_flaws`, `links` and
  the `pages` it reads, and with `[examples]` `examples`.

The [reference](reference.md) documents every function from its docstring.
