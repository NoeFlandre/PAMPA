# pampa-common

The code and tooling that the [Corpus](https://noeflandre.github.io/PAMPA/corpus/),
[Photos](https://noeflandre.github.io/PAMPA/photos/) and [Assessment](https://noeflandre.github.io/PAMPA/assessment/) share,
written once. The [reference](reference.md) documents every function.

| Modules of `pampa_common` | What they do | Extra |
|---|---|---|
| `hub`, `retry` | read and write on the Hub: paced, retried, and only to pull requests ([decision](adr/0001-one-door-to-the-hub.md)) | `hub` |
| `files` | write a file or a folder whole, or not at all | none |
| `parquet`, `made_by` | the one way to write a Parquet file, with [what made it](vocabulary.md#what-made-a-table) in its footer | `parquet` |
| `tables`, `rows`, `layout`, `contracts` | the description of the published tables, their rows as typed dictionaries, the names of their files, what they must hold before they are sent | none |
| `harrier` | the model that embeds every text, its revision and its instruction | none |
| `digest`, `text_keys` | the SHA-256 of a text, which keys texts, prompts and vectors | none |
| `osm` | the OpenStreetMap id behind a number of libosmium | none |
| `card`, `front_matter`, `skeleton`, `citation`, `stac` | what the dataset cards share, and the files beside them | none |
| `cli`, `failures` | the options that the command lines share, and what they say when they fail | none |
| `log`, `clock` | the [progress lines](development.md#saying-where-a-long-step-is) and the logs of the jobs, the time of day | none |
| `dispatch`, `marks` | the [Grid'5000 launcher](dispatch.md), and the pass marks of the [checks of the real models](real-check.md) | none |
| `pinned` | files from outside the Hub, refused if they changed | none |
| `countries` | the country and continent of a point | `places` |
| `world`, `worldmap`, `cells`, `vectors` | the look and the geometry of the maps, the H3 cell of each row, averages of more vectors than the memory holds | `maps` |
| `card_check`, `crosscheck`, `globs`, `steps`, `next_steps` | check a dataset, read file patterns, and say what a new version needs | `tools` |
| `links`, `examples`, `pages`, `inputs`, `page_flaws`, `versions` | check what comes from outside, and the links and examples of the pages | `tools`, `examples` |
| `columns`, `doc_names`, `doc_length`, `option_names`, `crap`, `mutation`, `limits`, `made_up`, `watch` | check the code and the docs | `tools` for `crap` and `mutation` |

[Development](development.md) says which command runs each check.
