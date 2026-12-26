"""Matching of templates within a tolerance.

A template is a window of m samples of a series. Two templates match when their Chebyshev distance is within the
tolerance r. Statistics such as `TemplateMatching` in `pyentrp.measures` count the matching pairs.

- ``tolerance.py``: `StandardDeviationTolerance` and the calibration of the tolerance on the original series.
- ``search.py``: the search for matching pairs, and `entropy_rate`, the functional of a value of a statistic of matches.

Read `match_blocks` in ``search.py`` first. Build a statistic of matches with `fit_matching` from ``tolerance.py`` and
with `count_matches` or `count_matches_per_template`.
"""

from .search import entropy_rate
from .tolerance import StandardDeviationTolerance

__all__ = [
    "StandardDeviationTolerance",
    "entropy_rate",
]
