"""Wavelet entropy, from the energy of a series at each level of the discrete wavelet transform."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import SupportsIndex

import numpy as np
from numpy.typing import ArrayLike  # noqa: TC002 - runtime annotation

from pyentrp._common.signal import as_float_without_integer_offset, rescale_signal
from pyentrp._common.validation import FloatArray, InsufficientDataError, Series, check_integer, settle
from pyentrp.distributions.distribution import Distribution
from pyentrp.distributions.information import shannon
from pyentrp.measure import DerivedSeries, FittedStatistic, compute_statistic


class Wavelet(StrEnum):
    """The Daubechies wavelets DB1 (Haar) to DB10. The number counts the vanishing moments of the wavelet."""

    DB1 = "db1"
    DB2 = "db2"
    DB3 = "db3"
    DB4 = "db4"
    DB5 = "db5"
    DB6 = "db6"
    DB7 = "db7"
    DB8 = "db8"
    DB9 = "db9"
    DB10 = "db10"

    __repr__ = Enum.__str__

    def low_pass(self) -> tuple[float, ...]:  # noqa: PLR0911 - one return for each wavelet
        """Return the coefficients of the orthonormal low-pass decomposition filter, 2 for each vanishing moment."""
        match self:
            case Wavelet.DB1:
                return (
                    0.7071067811865476,
                    0.7071067811865476,
                )
            case Wavelet.DB2:
                return (
                    -0.12940952255126037,
                    0.2241438680420134,
                    0.8365163037378079,
                    0.48296291314453416,
                )
            case Wavelet.DB3:
                return (
                    0.03522629188570953,
                    -0.08544127388202666,
                    -0.13501102001025458,
                    0.45987750211849154,
                    0.8068915093110925,
                    0.33267055295008263,
                )
            case Wavelet.DB4:
                return (
                    -0.010597401785069032,
                    0.0328830116668852,
                    0.030841381835560764,
                    -0.18703481171909309,
                    -0.027983769416859854,
                    0.6308807679298589,
                    0.7148465705529157,
                    0.2303778133088965,
                )
            case Wavelet.DB5:
                return (
                    0.0033357252854737712,
                    -0.012580751999081999,
                    -0.006241490212798274,
                    0.07757149384004572,
                    -0.032244869584638375,
                    -0.24229488706638203,
                    0.13842814590132074,
                    0.7243085284377729,
                    0.6038292697971896,
                    0.16010239797419293,
                )
            case Wavelet.DB6:
                return (
                    -0.0010773010853084796,
                    0.004777257510945511,
                    0.0005538422011614961,
                    -0.03158203931748603,
                    0.027522865530305727,
                    0.09750160558732304,
                    -0.12976686756726194,
                    -0.22626469396543983,
                    0.31525035170919763,
                    0.7511339080210954,
                    0.49462389039845306,
                    0.11154074335010947,
                )
            case Wavelet.DB7:
                return (
                    0.00035371379997452024,
                    -0.0018016407040474908,
                    0.0004295779729213665,
                    0.01255099855609984,
                    -0.01657454163066688,
                    -0.03802993693501441,
                    0.08061260915108308,
                    0.07130921926683026,
                    -0.22403618499387498,
                    -0.14390600392856498,
                    0.4697822874051931,
                    0.7291320908462351,
                    0.3965393194819173,
                    0.07785205408500918,
                )
            case Wavelet.DB8:
                return (
                    -0.00011747678412476953,
                    0.0006754494064505693,
                    -0.00039174037337694705,
                    -0.004870352993451574,
                    0.008746094047405777,
                    0.013981027917398282,
                    -0.044088253930794755,
                    -0.017369301001807547,
                    0.12874742662047847,
                    0.0004724845739132828,
                    -0.2840155429615469,
                    -0.015829105256349306,
                    0.5853546836542067,
                    0.6756307362972898,
                    0.31287159091429995,
                    0.05441584224310401,
                )
            case Wavelet.DB9:
                return (
                    3.93473203162716e-05,
                    -0.0002519631889427101,
                    0.00023038576352319597,
                    0.0018476468830562265,
                    -0.00428150368246343,
                    -0.004723204757751397,
                    0.022361662123679096,
                    0.00025094711483145197,
                    -0.06763282906132997,
                    0.03072568147933338,
                    0.14854074933810638,
                    -0.09684078322297646,
                    -0.2932737832791749,
                    0.13319738582500756,
                    0.6572880780513005,
                    0.6048231236901112,
                    0.24383467461259034,
                    0.038077947363878345,
                )
            case Wavelet.DB10:
                return (
                    -1.3264202894521244e-05,
                    9.358867032006959e-05,
                    -0.00011646685512928545,
                    -0.0006858566949597116,
                    0.001992405295185056,
                    0.001395351747052901,
                    -0.010733175483330575,
                    0.0036065535669561697,
                    0.033212674059341,
                    -0.029457536821875813,
                    -0.07139414716639708,
                    0.09305736460357235,
                    0.12736934033579325,
                    -0.19594627437737705,
                    -0.24984642432731538,
                    0.2811723436605775,
                    0.6884590394536035,
                    0.5272011889317256,
                    0.1881768000776915,
                    0.026670057900555554,
                )


def dwt_step(x: FloatArray, low: FloatArray, high: FloatArray) -> tuple[FloatArray, FloatArray]:
    """One level of the periodized discrete wavelet transform (pywt.dwt with mode="periodization")."""
    if len(x) % 2:
        x = np.append(x, x[-1])  # an odd length is extended by its last sample
    n, taps = len(x), len(low)
    # circular convolution, kept at every second sample, offset by half the filter length
    positions = 2 * np.arange(n // 2) + taps // 2
    approx, detail = np.zeros(n // 2), np.zeros(n // 2)
    for j in range(taps):
        shifted = x[(positions - j) % n]
        approx += low[j] * shifted
        detail += high[j] * shifted
    return approx, detail


@dataclass(frozen=True, slots=True, init=False)
class WaveletEnergy:
    """The energy of the detail coefficients at each level of the discrete wavelet transform of a series.

    Attributes
    ----------
    wavelet : Wavelet, default=Wavelet.DB4
        Daubechies wavelet, DB1 (Haar) to DB10.
    levels : int, optional
        Number of decomposition levels (>= 2), by default the largest useful number for the length of each series.

    """

    wavelet: Wavelet
    levels: int | None

    def __init__(self, *, wavelet: Wavelet = Wavelet.DB4, levels: SupportsIndex | None = None) -> None:
        wavelet = Wavelet(wavelet)
        settle(self, wavelet=wavelet, levels=None if levels is None else check_integer("levels", levels, 2))

    def fit(self, original: Series) -> FittedStatistic[Distribution]:
        """Return the fitted statistic of wavelet energies. There is nothing to calibrate."""
        # The shortest usable length depends on both settings, and `_compute` names the levels that a series allows.
        return FittedStatistic(self._compute, location_invariant=True)

    def _compute(self, derived: DerivedSeries) -> Distribution:
        x = as_float_without_integer_offset(derived.series)
        low = np.array(self.wavelet.low_pass())
        taps = len(low)
        # the decomposition high-pass filter is the alternating flip of the low-pass one
        high = np.array([(-1) ** (k + 1) * low[taps - 1 - k] for k in range(taps)])
        max_levels = math.floor(math.log2(len(x) / (taps - 1))) if len(x) >= taps - 1 else 0
        levels = max_levels if self.levels is None else self.levels
        if max_levels < 2 or levels > max_levels:
            raise InsufficientDataError(
                f"time_series is too short for {max(levels, 2)} levels with {self.wavelet} "
                f"(at most {max_levels} levels)."
            )
        if np.all(x == x[0]):
            return Distribution.from_weights(np.zeros(levels))

        # Leave room for filter accumulation and the detail norms while preserving small
        # coefficients. Each filter has L1 norm below 8 (at most 20 unit-norm taps).
        approx = rescale_signal(x, headroom=3 * levels + len(x).bit_length())
        detail_norms = np.empty(levels)
        for j in range(levels):
            approx, detail = dwt_step(approx, low, high)
            detail_norms[j] = np.hypot.reduce(detail)
        return Distribution.from_weights(rescale_signal(detail_norms) ** 2)


def wavelet_entropy(
    time_series: ArrayLike,
    *,
    wavelet: Wavelet = Wavelet.DB4,
    levels: SupportsIndex | None = None,
    normalize: bool = False,
) -> float:
    """Calculate wavelet entropy: the entropy of the distribution of the energy over the wavelet levels.

    The series is decomposed with the periodized orthogonal discrete wavelet transform. The energy of
    the detail coefficients of each level, relative to the total detail energy, gives a distribution
    over levels (frequency bands). The entropy of that distribution is low when one band dominates.

    Parameters
    ----------
    time_series : np.ndarray | list
        1D series of finite values.
    wavelet : Wavelet, default=Wavelet.DB4
        Daubechies wavelet, DB1 (Haar) to DB10.
    levels : int, optional
        Number of decomposition levels (>= 2). Defaults to the largest useful number,
        floor(log2(n / (filter length - 1))), as pywt.dwt_max_level.
    normalize : bool, default=False
        Divide by log2(levels), so the result is between 0 and 1.

    Returns
    -------
    wavelet_e : float
        Wavelet entropy in bits (or normalized). 0.0 when the detail coefficients have no energy.

    Notes
    -----
    The final approximation coefficients are left out of the energy distribution, as in Rosso et al.,
    whose relative energies run over the resolution (detail) levels.

    Raises
    ------
    TypeError
        If levels is not an integer, or normalize is not a boolean.
    ValueError
        If wavelet is unknown, or levels is below 2 or above the largest useful number.
        If time_series is not 1D, contains non-finite values or is too short for two levels.

    References
    ----------
    .. [1] Rosso, O. A., Blanco, S., Yordanova, J., Kolev, V., Figliola, A., Schurmann, M., & Basar, E.
           (2001). Wavelet entropy: A new tool for analysis of short duration brain electrical signals.
           Journal of Neuroscience Methods, 105(1), 65-75.

    Examples
    --------
    >>> import numpy as np
    >>> round(wavelet_entropy(np.random.default_rng(0).standard_normal(1024)), 3)
    1.926

    """
    return shannon(compute_statistic(time_series, WaveletEnergy(wavelet=wavelet, levels=levels)), normalize=normalize)
