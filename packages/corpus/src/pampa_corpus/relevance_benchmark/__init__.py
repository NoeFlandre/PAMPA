"""The land-use relevance benchmark that chose the two models labelling the corpus (ADR 0003).

Fifty-two runs label 300 human-labelled sentences in 85 languages (25,500 items) as relevant to land use or
not. The results are ``benchmarks/relevance/`` in the PAMPA Corpus on the Hub. The code that ran the
benchmark is not ported yet (#515). This package reads and lays out what it published.

* ``fold``: folds the folder's old ``reports/`` into the tables beside them, and checks no value is lost.
* ``card``: the folder's ``README.md``, written from ``results.csv`` and ``thresholds.csv``.
"""
