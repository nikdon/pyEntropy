"""How does it change across time scales?

A procedure derives new series from a series, such as the means of blocks of samples, and applies a measure to them.
It knows no particular measure.

- ``decomposition.py``: the derived series: `coarse_grain`, its offsets and the hierarchical decomposition.
- ``procedures.py``: `multiscale`, `composite_multiscale`, `refined_composite_multiscale` and `hierarchical`.
- ``result.py``: `MultiscaleResult`, the values of a procedure with the value of the statistic behind each of them.

Start with ``procedures.py``. A new way to derive series is a new function like `scale_grid` in ``decomposition.py``.
"""  # noqa: D400 - the question that the package answers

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
