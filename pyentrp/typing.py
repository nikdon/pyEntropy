"""Types for annotations in code that extends pyentrp.

`Series` is a validated series, `Kind` the kind of a derived series, and `WindowWeights` a function that weights
the windows of ordinal patterns.
"""

from pyentrp._common.validation import Series
from pyentrp.measure import Kind
from pyentrp.measures.permutation import WindowWeights

__all__ = ["Kind", "Series", "WindowWeights"]
