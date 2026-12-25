"""How often does each outcome occur?

A statistic such as `OrdinalPatterns` computes a `Distribution` from a series, here that of its ordinal patterns. An
information measure turns it into a number, and an estimator into another distribution. The statistics are in
`pyentrp.measures`.

- ``distribution.py``: `Distribution`, the counts, weights or probabilities of outcomes.
- ``patterns.py``: the patterns of the windows of a series, and `PatternSequence`, their order in time.
- ``information.py``: entropies and other functions of a distribution.
- ``estimators.py``: probability and entropy estimators for few observations.
- ``pooling.py``: one distribution from the distributions of several series.

Start with ``distribution.py``. To add a function of a distribution, write it like those of ``information.py``. To
build a statistic of patterns, use `window_codes` and `pattern_distribution` of ``patterns.py``.
"""  # noqa: D400 - the question that the package answers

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
