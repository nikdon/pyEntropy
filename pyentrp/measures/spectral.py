"""Spectral entropy, from the power of a series at each frequency."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import SupportsFloat, SupportsIndex

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import as_float_without_integer_offset, rescale_signal
from pyentrp._common.validation import FloatArray, InsufficientDataError, Series, check_integer, settle
from pyentrp.distributions.distribution import Distribution
from pyentrp.distributions.information import shannon
from pyentrp.measure import DerivedSeries, FittedStatistic, SeriesKind, compute_statistic


class SpectrumMethod(StrEnum):
    """How spectral entropy estimates the power spectrum.

    - PERIODOGRAM: the periodogram of the whole series.
    - WELCH: the mean periodogram of half-overlapping segments, with Hann windows.
    """

    PERIODOGRAM = "periodogram"
    WELCH = "welch"

    __repr__ = Enum.__str__


def one_sided_power(segments: FloatArray, window: FloatArray) -> FloatArray:
    """Return relative one-sided power of detrended segments, averaged over the rows.

    The common density factor cancels when the spectrum is normalized to probabilities.

    """
    n = segments.shape[1]
    centered = segments.copy()
    # Averaging identical floats can round away from their common value or overflow.
    centered[np.all(segments == segments[:, :1], axis=1)] = 0.0
    centered = rescale_signal(centered)
    # Remove the baseline before taking the mean, so rounding the mean cannot leave a large DC component.
    centered -= centered[:, :1]
    centered -= centered.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * window, axis=1)) ** 2
    # every frequency but 0 (and the Nyquist frequency for even n) stands for its negative twin too
    power[:, 1 : None if n % 2 else -1] *= 2.0
    return power.mean(axis=0)


@dataclass(frozen=True, slots=True, init=False)
class PowerSpectrum:
    """The power at each frequency of a series, or at those inside a band.

    The outcomes label the frequencies in the units of `fs`. If float64 does not tell adjacent
    frequencies apart, the distribution uses implicit bin indices. The statistic has no default pooling function.

    Attributes
    ----------
    fs : float, default=1.0
        Sampling frequency of the original series. A derived series has fs divided by its scale.
    method : SpectrumMethod, default=SpectrumMethod.PERIODOGRAM
        Spectrum estimate: PERIODOGRAM, of the whole series, or WELCH, the mean periodogram of half-overlapping
        segments.
    nperseg : int, optional
        Segment length for Welch's method (>= 2), see `spectral_entropy`. The periodogram ignores it and stores None.
    band : tuple of float, optional
        Keep only the frequencies f with band[0] <= f <= band[1] (in the units of fs).

    """

    fs: float
    method: SpectrumMethod
    nperseg: int | None
    band: tuple[float, float] | None

    def __init__(
        self,
        *,
        fs: SupportsFloat = 1.0,
        method: SpectrumMethod = SpectrumMethod.PERIODOGRAM,
        nperseg: SupportsIndex | None = None,
        band: tuple[SupportsFloat, SupportsFloat] | None = None,
    ) -> None:
        fs = float(fs)
        if not (fs > 0 and math.isfinite(fs)):
            raise ValueError("fs must be a positive finite number.")
        method = SpectrumMethod(method)
        segment = (
            check_integer("nperseg", nperseg, 2) if method == SpectrumMethod.WELCH and nperseg is not None else None
        )
        edges = None
        if band is not None:
            low, high = float(band[0]), float(band[1])
            if not (0 <= low < high <= fs / 2):
                raise ValueError("band must be (low, high) with 0 <= low < high <= fs / 2.")
            edges = low, high
        settle(self, fs=fs, method=method, nperseg=segment, band=edges)

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Return the fitted statistic of power spectra. There is nothing to calibrate."""
        # two samples are the shortest series with a frequency other than 0
        return FittedStatistic(self._compute, min_length=2, check_kind=self._check_kind, location_invariant=True)

    def _check_kind(self, kind: SeriesKind) -> None:
        if self.band is not None and kind == SeriesKind.DIFFERENCE:
            raise ValueError("band needs depth=1 in hierarchical: half differences mirror the frequency axis.")

    def _compute(self, derived: DerivedSeries) -> Distribution:
        self._check_kind(derived.kind)
        fs = self.fs / derived.scale
        # Compare frequencies, not FFT bins: a band just above the highest frequency can end in the last bin.
        # The margin covers the rounding of the division, here and in a band edge computed by the caller.
        if self.band is not None and (fs == 0 or self.band[1] > fs / 2 + 2 * math.ulp(fs / 2)):
            raise InsufficientDataError(f"band goes above {fs / 2:g}, the highest frequency of the series.")
        x = as_float_without_integer_offset(derived.series)
        match self.method:
            case SpectrumMethod.PERIODOGRAM:
                n_fft = len(x)
                power = one_sided_power(x[None, :], np.ones(n_fft))
            case SpectrumMethod.WELCH:
                n_fft = min(256 if self.nperseg is None else self.nperseg, len(x))
                hop = n_fft - n_fft // 2
                segments = sliding_window_view(x, n_fft)[::hop]
                # periodic Hann window, as scipy.signal.get_window("hann", n_fft)
                window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
                power = one_sided_power(segments, window)
        first, stop = 0, len(power)
        if self.band is not None:
            # Both band edges are inclusive. Allow for rounding when converting them to bin indices.
            low, high = self.band
            left, right = low / fs * n_fft, high / fs * n_fft
            first = max(1, math.ceil(left - 2 * math.ulp(left))) if low > 0 else 0
            stop = min(stop, math.floor(right + 2 * math.ulp(right)) + 1)
            if stop - first < 2:
                raise InsufficientDataError("band holds fewer than two frequencies of the spectrum.")

        frequencies = (np.arange(first, stop, dtype=np.float64) / n_fft) * fs
        outcomes = None if np.any(frequencies[1:] <= frequencies[:-1]) else frequencies
        return Distribution.from_weights(power[first:stop], outcomes=outcomes, total_outcomes=stop - first)


def spectral_entropy(
    time_series: ArrayLike,
    *,
    fs: SupportsFloat = 1.0,
    method: SpectrumMethod = SpectrumMethod.PERIODOGRAM,
    nperseg: SupportsIndex | None = None,
    normalize: bool = False,
    band: tuple[SupportsFloat, SupportsFloat] | None = None,
) -> float:
    """Calculate spectral entropy: the entropy of the distribution of the power over the frequencies.

    It is the Shannon entropy of the normalized power spectral density. A flat spectrum (white noise) gives the
    largest value and a single sinusoid the smallest. The spectrum is the periodogram or Welch's estimate,
    computed as scipy.signal.periodogram and scipy.signal.welch do by default (constant detrending, one-sided
    density, Hann window for Welch).

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values, with at least two samples.
    fs : float, default=1.0
        Sampling frequency in Hz. It only sets the units of `band`, and the entropy does not depend on it. The
        multiscale procedures take the fs of the original series.
    method : SpectrumMethod, default=SpectrumMethod.PERIODOGRAM
        Spectrum estimate: PERIODOGRAM, of the whole series, or WELCH, the mean periodogram of half-overlapping
        segments.
    nperseg : int, optional
        Segment length for Welch's method (half-overlapping Hann windows), 256 by default and at most the
        length of the series. The periodogram ignores it.
    normalize : bool, default=False
        Divide by log2 of the number of frequencies, so the result is between 0 and 1.
    band : tuple of float, optional
        Keep only the frequencies f with band[0] <= f <= band[1] (in the units of fs).

    Returns
    -------
    spec : float
        Spectral entropy in bits (or normalized). 0.0 when the spectrum has no power, e.g. a constant
        series.

    Raises
    ------
    TypeError
        If nperseg is not an integer with method=SpectrumMethod.WELCH, or normalize is not a boolean.
    ValueError
        If fs is not a positive finite number, method is unknown, or nperseg < 2 with method=SpectrumMethod.WELCH.
        If band is not an increasing pair within [0, fs / 2] or holds fewer than two frequencies.
        If time_series is not 1D, contains non-finite values or has fewer than two samples.

    References
    ----------
    .. [1] Inouye, T., Shinosaki, K., Sakamoto, H., Toi, S., Ukai, S., Iyama, A., Katsuda, Y., & Hirano,
           M. (1991). Quantification of EEG irregularity by use of the entropy of the power spectrum.
           Electroencephalography and Clinical Neurophysiology, 79(3), 204-210.

    Examples
    --------
    >>> import numpy as np
    >>> t = np.arange(1000) / 100
    >>> round(spectral_entropy(np.sin(2 * np.pi * 5 * t), fs=100, normalize=True), 3)
    0.0

    """
    spectrum = PowerSpectrum(fs=fs, method=method, nperseg=nperseg, band=band)
    return shannon(compute_statistic(time_series, spectrum), normalize=normalize)
