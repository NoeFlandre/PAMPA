# PAMPA Photos

Code that recovers the photos behind the public links of the geotagged photo table of the PAMPA Corpus,
stores them as Parquet in [`NoeFlandre/PAMPA-Photos`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos),
and describes each one: SigLIP2 embeddings, a landscape score, and a one-paragraph caption.

- [How it's built](pipeline.md): every step of the pipeline, in order, and how it writes to the Hub.
- [Commands](commands.md): every command and its options.
- [Running on Grid'5000](grid5000.md): settings, the caption launcher and the other heavy jobs.
- [Development](development.md): the layout of the code and the rules of this package. The checks are on [the shared page](https://noeflandre.github.io/PAMPA/common/development/).
- [API reference](reference.md): the package's modules.
- [Grid'5000 jobs](https://noeflandre.github.io/PAMPA/common/abaca/): the images, settings and rules of the sites that all packages share.
- [Status](status.md): what is done and what is next.
