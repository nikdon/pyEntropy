"""Details that every part of the library uses: how are input and signals handled?

- ``validation.py``: checks of series and settings, warnings and `InsufficientDataError`.
- ``signal.py``: windows, `time_delay_embedding` and scaling.
- ``batch.py``: the rows of a batch, the arrays of results and views that protect the input.

The underscore marks that you need not read this package to understand the library. Its two public names are also in
``pyentrp``, which is where to import them from.
"""  # noqa: D400 - the question that the package answers

from .signal import time_delay_embedding
from .validation import InsufficientDataError

__all__ = [
    "InsufficientDataError",
    "time_delay_embedding",
]
