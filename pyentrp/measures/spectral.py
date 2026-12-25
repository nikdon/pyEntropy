"""Spectral entropy, from the power of a series at each frequency.

`PowerSpectrum` is the statistic, and `spectral_entropy` the measure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, SupportsFloat, SupportsIndex, get_args

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import rescale_signal
from pyentrp._common.validation import FloatArray, InsufficientDataError, Series, check_choice, check_integer, settle
from pyentrp.distributions.distribution import Distribution
from pyentrp.distributions.information import shannon
from pyentrp.measure import DerivedSeries, FittedStatistic, compute_statistic

SpectrumMethod = Literal["periodogram", "welch"]


def one_sided_power(segments: FloatArray, window: FloatArray) -> FloatArray:
    """Return relative one-sided power of detrended segments, averaged over the rows.

    The common density factor cancels when the spectrum is normalized to probabilities.

    """
    n = segments.shape[1]
    centered = segments.copy()
    # Averaging identical floats can round away from their common value or overflow.
    centered[np.all(segments == segments[:, :1], axis=1)] = 0.0
    centered = rescale_signal(centered)
    centered -= centered.mean(axis=1, keepdims=True)
    power = np.abs(np.fft.rfft(centered * window, axis=1)) ** 2
    # every frequency but 0 (and the Nyquist frequency for even n) stands for its negative twin too
    power[:, 1 : None if n % 2 else -1] *= 2.0
    return power.mean(axis=0)


@dataclass(frozen=True, slots=True, init=False)
class PowerSpectrum:
    """The power at each frequency of a series, or at those inside a band.

    The outcomes are the frequencies, so series of different lengths have different outcomes and there is no rule to
    pool their spectra.

    Attributes
    ----------
    fs : float, default=1.0
        Sampling frequency of the original series. A derived series has fs divided by its scale.
    method : {"periodogram", "welch"}, default="periodogram"
        Spectrum estimate.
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
        method: SpectrumMethod = "periodogram",
        nperseg: SupportsIndex | None = None,
        band: tuple[SupportsFloat, SupportsFloat] | None = None,
    ) -> None:
        """Check and store the settings, described under Attributes."""
        fs = float(fs)
        if not (fs > 0 and math.isfinite(fs)):
            raise ValueError("fs must be a positive finite number.")
        check_choice("method", method, get_args(SpectrumMethod))
        segment = check_integer("nperseg", nperseg, 2) if method == "welch" and nperseg is not None else None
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
        return FittedStatistic(self._compute, min_length=2)

    def _compute(self, derived: DerivedSeries) -> Distribution:
        if self.band is not None and derived.kind == "difference":
            raise ValueError("band needs depth=1 in hierarchical: half differences mirror the frequency axis.")
        fs = self.fs / derived.scale
        # Compare frequencies, not FFT bins: a band just above the highest frequency can end in the last bin.
        # The margin covers the rounding of the division, here and in a band edge computed by the caller.
        if self.band is not None and self.band[1] > fs / 2 + 2 * math.ulp(fs / 2):
            raise InsufficientDataError(f"band goes above {fs / 2:g}, the highest frequency of the series.")
        x = derived.series.astype(float, copy=False)
        if self.method == "periodogram":
            n_fft = len(x)
            power = one_sided_power(x[None, :], np.ones(n_fft))
        else:
            n_fft = min(256 if self.nperseg is None else self.nperseg, len(x))
            hop = n_fft - n_fft // 2
            segments = sliding_window_view(x, n_fft)[::hop]
            # periodic Hann window, as scipy.signal.get_window("hann", n_fft)
            window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
            power = one_sided_power(segments, window)
        if self.band is None:
            return Distribution.from_weights(power)

        # Both band edges are inclusive. Allow for rounding in the two operations
        # converting each frequency to its (possibly fractional) FFT bin index.
        low, high = self.band
        left = low / fs * n_fft
        right = high / fs * n_fft
        first = max(1, math.ceil(left - 2 * math.ulp(left))) if low > 0 else 0
        last = math.floor(right + 2 * math.ulp(right))
        if last <= first:
            raise InsufficientDataError("band holds fewer than two frequencies of the spectrum.")
        return Distribution.from_weights(power[first : last + 1])


def spectral_entropy(
    time_series: ArrayLike,
    *,
    fs: SupportsFloat = 1.0,
    method: SpectrumMethod = "periodogram",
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
        Sampling frequency, in Hz. Only used to express `band`; the entropy itself does not depend on it.
        The multiscale methods take the one of the original series.
    method : {"periodogram", "welch"}, default="periodogram"
        Spectrum estimate.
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
        If nperseg is not an integer with method="welch".
    ValueError
        If fs is not a positive finite number, method is unknown, or nperseg < 2 with method="welch".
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
