"""Template matching: the search for similar windows of a series.

A template is a short window of a series. Two templates match when their Chebyshev distance is within the tolerance r.
The Chebyshev distance is the largest difference between samples at the same position. Statistics such as
`TemplateMatching` in `pyentrp.measures` count the matching pairs.

- ``tolerance.py``: `StandardDeviationTolerance`, and the code that sets r from the original series.
- ``search.py``: the search for matching pairs, and `entropy_rate`, which turns the result of a statistic such as
  `TemplateMatching` into an entropy rate.

Read `match_blocks` in ``search.py`` first. To write a new statistic of matches, set the tolerance with `fit_matching`
from ``tolerance.py``. Then count the pairs with `count_matches` or `count_matches_per_template` from ``search.py``.
"""

from .search import entropy_rate
from .tolerance import StandardDeviationTolerance, ToleranceReference

__all__ = [
    "StandardDeviationTolerance",
    "ToleranceReference",
    "entropy_rate",
]
