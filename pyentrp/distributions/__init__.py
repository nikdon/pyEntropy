"""Distributions of outcomes and functions of them.

A statistic such as `OrdinalPatterns` in `pyentrp.measures` computes a `Distribution` from a series. Information
measures turn a distribution into a number. Estimators for few observations return a distribution or an entropy.

- ``distribution.py``: `Distribution`, the counts, weights or probabilities of outcomes.
- ``patterns.py``: patterns of the windows of a series, and `PatternSequence`, their order in time.
- ``information.py``: entropies and other functions of a distribution.
- ``estimators.py``: estimators of probabilities and entropy for few observations.
- ``pooling.py``: one distribution from those of several series.

Read ``distribution.py`` first. Write a new function of a distribution like `shannon` in ``information.py``. Build a
statistic of patterns with `window_codes` and `pattern_distribution` from ``patterns.py``.
"""

from .distribution import Distribution
from .estimators import additive_smoothing, chao_shen, james_stein, miller_madow
from .information import disequilibrium, jensen_shannon_complexity, renyi, shannon, tsallis
from .patterns import PatternSequence
from .pooling import mean_distribution, pooled_counts

__all__ = [
    "Distribution",
    "PatternSequence",
    "additive_smoothing",
    "chao_shen",
    "disequilibrium",
    "james_stein",
    "jensen_shannon_complexity",
    "mean_distribution",
    "miller_madow",
    "pooled_counts",
    "renyi",
    "shannon",
    "tsallis",
]
