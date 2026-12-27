"""Distributions and functions of a distribution.

For example, `OrdinalPatterns` in `pyentrp.measures` counts each ordinal pattern in a series and returns a
`Distribution`. A function such as `shannon` then turns the `Distribution` into a number.

- ``distribution.py``: `Distribution`, the counts, weights or probabilities of outcomes.
- ``patterns.py``: patterns of the windows of a series, and `PatternSequence`, the patterns in time order.
- ``information.py``: entropies and other functions of a distribution.
- ``estimators.py``: estimators for few observations. Each returns a new `Distribution` or an entropy.
- ``pooling.py``: functions that combine the distributions of several series into one.

Read ``distribution.py`` first. To write a new function of a distribution, follow `shannon` in ``information.py``. To
build a new statistic of patterns, start from `window_codes` and `pattern_distribution` in ``patterns.py``.
"""

from .distribution import Distribution, DistributionKind, DistributionStatus
from .estimators import additive_smoothing, chao_shen, james_stein, miller_madow
from .information import disequilibrium, jensen_shannon_complexity, renyi, shannon, tsallis
from .patterns import PatternSequence
from .pooling import mean_distribution, pooled_counts

__all__ = [
    "Distribution",
    "DistributionKind",
    "DistributionStatus",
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
