"""What the command line shows in its help, in a module that needs only the standard library.

``pampa-corpus --help`` reads these without loading the libraries of any step. The steps read them from here.
"""

from enum import StrEnum

EMBED_BUCKET = "NoeFlandre/georeset-embeddings"  # the work and the results of the embedding jobs
EXPLORER_SAMPLE = 1_500_000  # sentences in the explorer's sample
EXTRACTS_INDEX = "extracts.csv"  # one row per Geofabrik extract, as geofabrik.INDEX_SCHEMA
PARETO_FIGURE = "benchmarks/relevance/plots/pareto.png"


class Source(StrEnum):
    """The upstream datasets of the Corpus."""

    DESCRIPTION = "description"
    WEBSITE = "website"
    WIKI = "wiki"
