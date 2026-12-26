"""Measures across time scales.

A procedure derives new series from a series, such as the means of consecutive blocks of samples. It then applies a
measure to each new series.

- ``decomposition.py``: functions that derive new series, such as `coarse_grain`.
- ``procedures.py``: `multiscale`, `composite_multiscale`, `refined_composite_multiscale` and `hierarchical`.
- ``result.py``: `MultiscaleResult`, the values of a procedure with diagnostics for each value.

Read ``procedures.py`` first. To add a way of deriving series, write a function that returns a `Grid`, like `tree_grid`.
Then write a procedure that uses the `Grid`, like `hierarchical`.
"""

from .decomposition import CoarseGraining, coarse_grain
from .procedures import composite_multiscale, hierarchical, multiscale, refined_composite_multiscale
from .result import MultiscaleResult, MultiscaleStatus

__all__ = [
    "CoarseGraining",
    "MultiscaleResult",
    "MultiscaleStatus",
    "coarse_grain",
    "composite_multiscale",
    "hierarchical",
    "multiscale",
    "refined_composite_multiscale",
]
