"""The root card of the assessment dataset: what it is, how each eval works, results.

Every published pool has a place: EUNIS and WorldCover, on corpus sentences and on
photo captions. The card reads like a dataset paper in short: a summary, how to load
the data, the method, the results, the limitations and how to cite it.

- ``readme``: the whole card, from the pools' runs.
- ``pools``: what the card reads from one pool's run, and the pools of each eval.
- ``headline``: the best pool of each eval, and the findings drawn from the scores.
- ``folders``: the tables of each pool's folder, for the dataset configs.
"""

from pampa_assessment.comparison.folders import folder_files
from pampa_assessment.comparison.headline import takeaways
from pampa_assessment.comparison.pools import Variant
from pampa_assessment.comparison.readme import render_comparison

__all__ = [
    "Variant",
    "folder_files",
    "render_comparison",
    "takeaways",
]
