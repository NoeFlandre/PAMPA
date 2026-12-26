# pampa-common

The code and tooling that the PAMPA packages share, written once and used, as a path dependency, by
[`packages/corpus`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus),
[`packages/assessment`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/assessment) and
[`packages/photos`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos).

- **The Hub**, with the `[hub]` extra: `hub`, the one door to the Hugging Face Hub
  ([decision](adr/0001-one-door-to-the-hub.md)).
- **Runtime**, stdlib only, so the jobs' images gain no dependency: `retry` (the Hub retry policy),
  `dispatch` (the [GPU dispatcher](dispatch.md); how the jobs run: [Grid'5000 jobs](abaca.md)), `stac` and `citation` (each dataset's STAC Collection and `CITATION.cff`),
  `front_matter` (each card's YAML header, block style), `layout` (the shard file names and footer
  metadata of the [column vocabulary](vocabulary.md)), `digest` (the SHA-256 of a text that keys texts,
  prompts and vectors), `card` (the tables of the three dataset cards, the version
  they describe, their link to the code and the image it ran from) and `cli` (the option parsers the command lines share).
- **Development checks**, with the `[tools]` extra: `crap`, `mutation`, `card_check` and `links`. With `[examples]`: `examples`.

The [reference](reference.md) documents every function from its docstring.
