"""Measures across time scales.

A procedure derives new series from a series, such as means of blocks of samples, and applies a measure to them.

- ``decomposition.py``: `coarse_grain`, its offsets and the hierarchical decomposition, which derive the series.
- ``procedures.py``: `multiscale`, `composite_multiscale`, `refined_composite_multiscale` and `hierarchical`.
- ``result.py``: `MultiscaleResult`, the values of a procedure, with the value of the statistic and the status for each.

Read ``procedures.py`` first. To add a way of deriving series, write a function that returns a
`Grid`, like `tree_grid`. Then write a procedure that uses it, like `hierarchical`.
"""

from .decomposition import coarse_grain
from .procedures import composite_multiscale, hierarchical, multiscale, refined_composite_multiscale
from .result import MultiscaleResult

__all__ = [
    "MultiscaleResult",
    "coarse_grain",
    "composite_multiscale",
    "hierarchical",
    "multiscale",
    "refined_composite_multiscale",
]
