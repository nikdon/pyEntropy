"""How often do similar templates repeat?

A template of a series matches another one if their distance is within the tolerance r. The statistics of template
matches in `pyentrp.measures`, such as `TemplateMatching`, count these pairs with the tools of this package.

- ``tolerance.py``: `StandardDeviationTolerance` and the calibration of the tolerance on the original series.
- ``search.py``: the search for matching pairs, and `entropy_rate`, the functional of a value of these statistics.

Start with ``search.py``, at `match_blocks`. To build a statistic of matches, calibrate it with `fit_matching` of
``tolerance.py`` and count with `count_matches` or `count_matches_per_template`.
"""  # noqa: D400 - the question that the package answers

from .search import entropy_rate
from .tolerance import StandardDeviationTolerance

__all__ = [
    "StandardDeviationTolerance",
    "entropy_rate",
]
