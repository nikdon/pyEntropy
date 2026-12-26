"""Input checks, signal operations and batches of series.

- ``validation.py``: checks of series and settings, warnings and `InsufficientDataError`.
- ``signal.py``: windows, `time_delay_embedding` and scaling.
- ``batch.py``: the rows of a batch, result arrays and views that protect the input.

Import `time_delay_embedding` and `InsufficientDataError` from ``pyentrp``, not from this private package.
"""

from .signal import time_delay_embedding
from .validation import InsufficientDataError

__all__ = [
    "InsufficientDataError",
    "time_delay_embedding",
]
