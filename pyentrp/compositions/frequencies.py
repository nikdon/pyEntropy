"""Compositions of the measures of frequencies and components: power, singular values and wavelet energies."""

from __future__ import annotations

from functools import partial
from typing import SupportsFloat, SupportsIndex

from pyentrp._common.validation import check_boolean, check_order
from pyentrp.distributions import Distribution, renyi, shannon, tsallis
from pyentrp.measure import Measure
from pyentrp.measures import PowerSpectrum, SingularSpectrum, WaveletEnergy
from pyentrp.measures.spectral import SpectrumMethod
from pyentrp.measures.wavelet import Wavelet


def spectral_entropy(
    *,
    fs: SupportsFloat = 1.0,
    method: SpectrumMethod = SpectrumMethod.PERIODOGRAM,
    nperseg: SupportsIndex | None = None,
    normalize: bool = False,
    band: tuple[SupportsFloat, SupportsFloat] | None = None,
) -> Measure[Distribution, float]:
    """Compose spectral entropy: the entropy of the distribution of the power over the frequencies.

    Parameters
    ----------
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
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Inouye, T., Shinosaki, K., Sakamoto, H., Toi, S., Ukai, S., Iyama, A., Katsuda, Y., & Hirano,
           M. (1991). Quantification of EEG irregularity by use of the entropy of the power spectrum.
           Electroencephalography and Clinical Neurophysiology, 79(3), 204-210.

    """
    spectrum = PowerSpectrum(fs=fs, method=method, nperseg=nperseg, band=band)
    normalize = check_boolean("normalize", normalize)
    return Measure(spectrum, partial(shannon, normalize=normalize))


def svd_entropy(
    *, m: SupportsIndex = 3, delay: SupportsIndex = 1, normalize: bool = False
) -> Measure[Distribution, float]:
    """Compose SVD entropy: the entropy of the normalized singular values of the delay-embedding matrix.

    Parameters
    ----------
    m : int, default=3
        Embedding dimension (number of columns of the embedding matrix, >= 1).
    delay : int, default=1
        Time delay between the columns.
    normalize : bool, default=False
        Divide by log2(m), so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Roberts, S. J., Penny, W., & Rezek, I. (1999). Temporal and spatial complexity measures for
           electroencephalogram based brain-computer interfacing. Medical & Biological Engineering &
           Computing, 37(1), 93-98.

    """
    normalize = check_boolean("normalize", normalize)
    return Measure(SingularSpectrum(m=m, delay=delay), partial(shannon, normalize=normalize))


def wavelet_entropy(
    *, wavelet: Wavelet = Wavelet.DB4, levels: SupportsIndex | None = None, normalize: bool = False
) -> Measure[Distribution, float]:
    """Compose wavelet entropy: the entropy of the distribution of the energy over the wavelet levels.

    Parameters
    ----------
    wavelet : Wavelet, default=Wavelet.DB4
        Daubechies wavelet, DB1 (Haar) to DB10.
    levels : int, optional
        Number of decomposition levels (>= 2). Defaults to the largest useful number, floor(log2(n / (filter length -
        1))), as pywt.dwt_max_level. A multiscale procedure computes this default for each derived series. Set levels to
        compare scales at the same levels.
    normalize : bool, default=False
        Divide by log2(levels), so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    References
    ----------
    .. [1] Rosso, O. A., Blanco, S., Yordanova, J., Kolev, V., Figliola, A., Schurmann, M., & Basar, E.
           (2001). Wavelet entropy: A new tool for analysis of short duration brain electrical signals.
           Journal of Neuroscience Methods, 105(1), 65-75.

    """
    normalize = check_boolean("normalize", normalize)
    return Measure(WaveletEnergy(wavelet=wavelet, levels=levels), partial(shannon, normalize=normalize))


def renyi_wavelet_entropy(
    *,
    wavelet: Wavelet = Wavelet.DB4,
    levels: SupportsIndex | None = None,
    q: SupportsFloat = 2.0,
    normalize: bool = False,
) -> Measure[Distribution, float]:
    """Compose Rényi wavelet entropy: the Rényi entropy of the energy over the wavelet levels.

    Parameters
    ----------
    wavelet : Wavelet, default=Wavelet.DB4
        Daubechies wavelet, DB1 (Haar) to DB10.
    levels : int, optional
        Number of decomposition levels (>= 2), by default the largest useful number for the length of the series.
    q : float, default=2
        Order of the Rényi entropy: a finite number > 0 other than 1.
    normalize : bool, default=False
        Divide by log2(levels), so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result is in bits, or between 0 and 1 if normalized.

    Raises
    ------
    TypeError
        If levels is not an integer, or normalize is not a boolean.
    ValueError
        If wavelet, levels or q is out of range.

    References
    ----------
    .. [1] Rosso, O. A., Martin, M. T., Figliola, A., Keller, K., & Plastino, A. (2006). EEG analysis using
           wavelet-based information tools. Journal of Neuroscience Methods, 153, 163-182.
           https://doi.org/10.1016/j.jneumeth.2005.10.009
    .. [2] Liang, Z., et al. (2015). EEG entropy measures in anesthesia. Frontiers in Computational Neuroscience,
           9, 16. https://doi.org/10.3389/fncom.2015.00016 (normalized form)

    Examples
    --------
    >>> x = [1, -1, 1, -1, 2, 2, -2, -2]
    >>> round(renyi_wavelet_entropy(wavelet=Wavelet.DB1, levels=2)(x), 3)
    0.556

    """
    energy = WaveletEnergy(wavelet=wavelet, levels=levels)
    normalize = check_boolean("normalize", normalize)
    return Measure(energy, partial(renyi, q=check_order(q), normalize=normalize))


def tsallis_wavelet_entropy(
    *,
    wavelet: Wavelet = Wavelet.DB4,
    levels: SupportsIndex | None = None,
    q: SupportsFloat = 2.0,
    normalize: bool = False,
) -> Measure[Distribution, float]:
    """Compose Tsallis wavelet entropy: the Tsallis entropy of the energy over the wavelet levels.

    Parameters
    ----------
    wavelet : Wavelet, default=Wavelet.DB4
        Daubechies wavelet, DB1 (Haar) to DB10.
    levels : int, optional
        Number of decomposition levels (>= 2), by default the largest useful number for the length of the series.
    q : float, default=2
        Entropic index of the Tsallis entropy: a finite number > 0 other than 1.
    normalize : bool, default=False
        Divide by the entropy of equal energy at every level, so the result is between 0 and 1.

    Returns
    -------
    Measure
        A measure whose result has no unit.

    Raises
    ------
    TypeError
        If levels is not an integer, or normalize is not a boolean.
    ValueError
        If wavelet, levels or q is out of range.

    References
    ----------
    .. [1] Rosso, O. A., Martin, M. T., & Plastino, A. (2003). Brain electrical activity analysis using
           wavelet-based informational tools (II): Tsallis non-extensivity and complexity measures. Physica A, 320,
           497-511. https://doi.org/10.1016/S0378-4371(02)01529-7
    .. [2] Liang, Z., et al. (2015). EEG entropy measures in anesthesia. Frontiers in Computational Neuroscience,
           9, 16. https://doi.org/10.3389/fncom.2015.00016 (normalized form)

    Examples
    --------
    >>> x = [1, -1, 1, -1, 2, 2, -2, -2]
    >>> round(tsallis_wavelet_entropy(wavelet=Wavelet.DB1, levels=2)(x), 3)
    0.32

    """
    energy = WaveletEnergy(wavelet=wavelet, levels=levels)
    normalize = check_boolean("normalize", normalize)
    return Measure(energy, partial(tsallis, q=check_order(q), normalize=normalize))
