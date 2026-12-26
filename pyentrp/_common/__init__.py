"""Helpers that check input and process signals.

- ``validation.py``: checks of series and settings, warnings and `InsufficientDataError`.
- ``signal.py``: windows, `time_delay_embedding` and scaling.
- ``batch.py``: handling of several series in one array, and views that protect the input.

Import `time_delay_embedding` and `InsufficientDataError` from ``pyentrp``, not from this private package.
"""

from .signal import time_delay_embedding
from .validation import InsufficientDataError

__all__ = [
    "InsufficientDataError",
    "time_delay_embedding",
]
