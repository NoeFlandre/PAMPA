"""The model that turns the texts of PAMPA into vectors, and the instruction it reads before each text.

The vectors of the Corpus, of the captions and of the Assessment can be compared only because the same model,
at the same revision, made them all behind the same instruction. After a change here, all must be made again.

The two explorers run without this package and hold a copy. ``inputs.csv`` lists the files with the revision.
"""

MODEL = "microsoft/harrier-oss-v1-0.6b"
REVISION = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"
PROMPT = "Instruct: Identify the land use or land cover described\nQuery: "
MAX_TOKENS = 512  # where a sentence is cut. Captions are longer and have their own limit
