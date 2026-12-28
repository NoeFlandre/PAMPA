"""What the published pools say side by side: the root card's figures and the findings it quotes.

The card's text is written by hand on the Hub. This package reads the scores behind it:

- ``pools``: what is read from one pool's run, and the pools of each eval.
- ``headline``: the best pool of each eval, and the findings and sizes the card quotes.
- ``chart_rows``, ``figures``: the points of the card's charts, and their drawing.
"""

from pampa_assessment.publish.comparison.pools import Variant

__all__ = ["Variant"]
