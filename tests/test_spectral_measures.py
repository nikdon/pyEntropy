import math
import unittest

import numpy as np

import pyentrp as pe
from pyentrp._common.validation import InsufficientDataError
from pyentrp.measures.wavelet import DAUBECHIES, dwt_step

RNG = np.random.default_rng(31)
X = RNG.standard_normal(500)


def _entropy_bits(power):
    p = power[power > 0] / power.sum()
    return float(-np.sum(p * np.log2(p)))


def _filters(name):
    low = np.array(DAUBECHIES[name])
    taps = len(low)
    return low, np.array([(-1) ** (k + 1) * low[taps - 1 - k] for k in range(taps)])


class TestSpectralEntropy(unittest.TestCase):
    def test_power_spectrum_retains_frequency_labels(self):
        x = np.arange(32)
        spectrum = pe.PowerSpectrum(fs=32, band=(4, 8))
        actual = pe.compute_statistic(x, spectrum)
        np.testing.assert_array_equal(actual.outcomes, [4, 5, 6, 7, 8])
        result = pe.multiscale(x, measure=pe.Measure(spectrum, pe.shannon), scales=[1, 2], diagnostics=True)
        np.testing.assert_array_equal(result.statistics[1].outcomes, [4, 5, 6, 7, 8])
        welch = pe.PowerSpectrum(fs=32, method="welch", nperseg=8)
        np.testing.assert_array_equal(pe.compute_statistic(x, welch).outcomes, [0, 4, 8, 12, 16])

    def test_spectral_entropy_at_unresolvable_frequency_spacing(self):
        x = [0, 1, 0, 0]
        self.assertEqual(pe.spectral_entropy(x, fs=math.ulp(0.0)), pe.spectral_entropy(x))

    def test_detrending_removes_large_offsets(self):
        x = np.array([0, 2, 4, 0, 4, 2, 2, 4])
        for options in ({}, {"method": "welch", "nperseg": 4}):
            expected = pe.spectral_entropy(x, **options)
            for recorded in (x + 1e16, x - 1e16, x + 2**62):
                with self.subTest(options=options, offset=recorded[0]):
                    self.assertAlmostEqual(pe.spectral_entropy(recorded, **options), expected, places=13)

    def test_sampling_rate_does_not_change_relative_power(self):
        x = [1.0, 0.0, 0.0, 0.0]
        self.assertEqual(pe.spectral_entropy(x, fs=1e308), pe.spectral_entropy(x))
        self.assertEqual(pe.spectral_entropy(x, fs=1e24, method="welch", band=(1e-300, 5e23)), 0.0)

    def test_relative_energy_at_extreme_amplitudes(self):
        x = np.array([1, -1, 0, 0, 1, 1, 0, 0], dtype=float)
        for measure, params in (
            (pe.spectral_entropy, {}),
            (pe.spectral_entropy, {"method": "welch", "nperseg": 4}),
            (pe.svd_entropy, {}),
            (pe.wavelet_entropy, {"wavelet": "db1"}),
        ):
            expected = measure(x, **params)
            for scale in (1e-200, 1e308):
                with self.subTest(measure=measure.__name__, params=params, scale=scale):
                    self.assertAlmostEqual(measure(scale * x, **params), expected)

    def test_closed_band_includes_decimal_endpoints(self):
        """An impulse has equal power at every interior positive frequency."""
        x = np.r_[1.0, np.zeros(99)]
        for fs, band in ((10, (0.2, 0.3)), (60, (1.8, 2.4))):
            with self.subTest(fs=fs, band=band):
                self.assertAlmostEqual(pe.spectral_entropy(x, fs=fs, band=band), 1.0)
        self.assertAlmostEqual(pe.spectral_entropy(x, fs=10, band=(0.1, 0.3)), math.log2(3))
        self.assertAlmostEqual(pe.spectral_entropy(x, fs=10, band=(0.1, 0.3 - 1e-12)), 1.0)

    def test_full_band_includes_nyquist(self):
        """Even segment lengths include the Nyquist bin for both estimators."""
        for options in ({}, {"method": "welch", "nperseg": 22}):
            x = X[:22] if not options else X
            self.assertEqual(
                pe.spectral_entropy(x, fs=100, band=(0, 50), **options),
                pe.spectral_entropy(x, fs=100, **options),
            )

    def _periodogram(self, x):
        """One-sided periodogram from the DFT definition, after removing the mean."""
        x = x - x.mean()
        n = len(x)
        k = np.arange(n // 2 + 1)
        basis = np.exp(-2j * np.pi * np.outer(k, np.arange(n)) / n)
        dft = np.sum(basis * x, axis=1)
        power = np.abs(dft) ** 2 / n
        power[1 : None if n % 2 else -1] *= 2
        return power

    def test_periodogram(self):
        """Take the entropy of the normalized periodogram, for even and odd lengths."""
        for x in (X, X[:333], np.sin(np.arange(256) / 3)):
            power = self._periodogram(x)
            self.assertAlmostEqual(pe.spectral_entropy(x), _entropy_bits(power), places=10)
            self.assertAlmostEqual(
                pe.spectral_entropy(x, normalize=True), _entropy_bits(power) / math.log2(len(power)), places=10
            )

    def test_extremes(self):
        """Give about 0 for a pure tone on a frequency bin and 0.0 for a constant series."""
        t = np.arange(1000) / 100
        self.assertLess(pe.spectral_entropy(np.sin(2 * np.pi * 5 * t), fs=100, normalize=True), 1e-6)
        self.assertEqual(pe.spectral_entropy(np.ones(100)), 0.0)
        self.assertGreater(pe.spectral_entropy(RNG.standard_normal(4096), normalize=True), 0.9)

    def test_band_and_welch(self):
        """Restrict to a frequency band, and average half-overlapping Hann-windowed segments for Welch."""
        nperseg = 64
        step = nperseg // 2
        window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nperseg) / nperseg)
        segments = [X[s : s + nperseg] for s in range(0, len(X) - nperseg + 1, step)]
        power = np.mean([np.abs(np.fft.rfft((seg - seg.mean()) * window)) ** 2 for seg in segments], axis=0)
        power[1:-1] *= 2
        self.assertAlmostEqual(pe.spectral_entropy(X, method="welch", nperseg=nperseg), _entropy_bits(power), places=12)
        freqs = np.fft.rfftfreq(nperseg, 1 / 10)
        keep = (freqs >= 1) & (freqs <= 3)
        self.assertAlmostEqual(
            pe.spectral_entropy(X, fs=10, method="welch", nperseg=nperseg, band=(1, 3)),
            _entropy_bits(power[keep]),
            places=12,
        )

    def test_constant_float_series(self):
        """Detrend a constant series exactly, even when computing its mean rounds or overflows."""
        for value in (0.1, np.finfo(float).max):
            x = np.full(61, value)
            for method in ("periodogram", "welch"):
                with self.subTest(value=value, method=method), np.errstate(over="raise"):
                    self.assertEqual(pe.spectral_entropy(x, method=method), 0.0)

    def test_welch_constant_segment_with_small_signal_in_another_segment(self):
        """Give an exactly constant segment zero power alongside a nearly constant segment."""
        nperseg = 61
        x = np.full(92, 0.1)
        x[-16:] = np.nextafter(0.1, np.inf)
        expected = pe.spectral_entropy(x[-nperseg:], method="welch")
        self.assertGreater(expected, 0.0)
        self.assertAlmostEqual(pe.spectral_entropy(x, method="welch", nperseg=nperseg), expected, places=12)

    def test_welch_ignores_unused_tail(self):
        x = [1.0] + [0.0] * 7
        expected = pe.spectral_entropy(x, method="welch", nperseg=4)
        self.assertGreater(expected, 0.0)
        self.assertEqual(pe.spectral_entropy([*x, 1e200], method="welch", nperseg=4), expected)

    def test_validation(self):
        """Reject bad sampling frequency, method, segment length and band."""
        self.assertRaises(ValueError, pe.spectral_entropy, X, fs=0)
        self.assertRaises(ValueError, pe.spectral_entropy, X, fs=1, method="multitaper")
        self.assertRaises(ValueError, pe.spectral_entropy, X, fs=1, method="welch", nperseg=1)
        self.assertRaises(ValueError, pe.spectral_entropy, X, fs=10, band=(3, 1))
        self.assertRaises(ValueError, pe.spectral_entropy, X, fs=10, band=(1, 6))
        self.assertRaises(InsufficientDataError, pe.spectral_entropy, [1.0])
        self.assertRaises(InsufficientDataError, pe.spectral_entropy, X, band=(0.0, 0.001))
        with self.assertRaisesRegex(ValueError, "nperseg"):
            pe.spectral_entropy([1.0], method="welch", nperseg=1)
        with self.assertRaisesRegex(ValueError, "band must be"):
            pe.spectral_entropy([1.0], band=(0.3, 0.1))


class TestSvdEntropy(unittest.TestCase):
    def test_scales_from_embedding_entries(self):
        x = [1e-200] + [0.0] * 4 + [1e200] + [0.0] * 5 + [1e-200]
        self.assertEqual(pe.svd_entropy(x, m=2, delay=10), 1.0)

    def test_normalization_uses_m_for_wide_embeddings(self):
        """Adding a zero singular value does not change the normalization for a fixed m."""
        for x in ([0, 1, 0, 0], [0, 1, 0, 0, 0]):
            self.assertAlmostEqual(pe.svd_entropy(x, m=3, normalize=True), 1 / math.log2(3))
        self.assertEqual(pe.svd_entropy([1, 2, 3], m=1, normalize=True), 0.0)

    def test_matches_definition(self):
        """Take the entropy of the normalized singular values of the embedding matrix (Roberts et al. 1999)."""
        for order, delay in ((2, 1), (3, 1), (5, 3)):
            n = len(X) - (order - 1) * delay
            embedded = np.stack([X[k * delay : k * delay + n] for k in range(order)], axis=1)
            s = np.linalg.svd(embedded, compute_uv=False)
            with self.subTest(order=order, delay=delay):
                self.assertAlmostEqual(pe.svd_entropy(X, m=order, delay=delay), _entropy_bits(s), places=12)
                self.assertAlmostEqual(
                    pe.svd_entropy(X, m=order, delay=delay, normalize=True),
                    _entropy_bits(s) / math.log2(order),
                    places=12,
                )

    def test_rank_one(self):
        """Give 0 for a rank-one embedding (a constant series) and for m = 1."""
        self.assertEqual(pe.svd_entropy(np.ones(50), m=3), 0.0)
        self.assertEqual(pe.svd_entropy(X, m=1), 0.0)


class TestWaveletEntropy(unittest.TestCase):
    def test_small_detail_bands_with_large_approximation(self):
        expected = _entropy_bits(np.array([2.0, 1.0]))
        for large in (1e200, np.finfo(float).max):
            for small in (1.0, 1e-200):
                with self.subTest(large=large, small=small):
                    x = [large] * 4 + [small, -small, small, small]
                    self.assertAlmostEqual(pe.wavelet_entropy(x, wavelet="db1", levels=2), expected)

    def test_filters_are_orthonormal(self):
        """Use orthonormal Daubechies filters: unit norm, sum sqrt(2), orthogonal even shifts."""
        for name in DAUBECHIES:
            low, high = _filters(name)
            with self.subTest(name=name):
                self.assertAlmostEqual(np.dot(low, low), 1.0, places=12)
                self.assertAlmostEqual(low.sum(), math.sqrt(2), places=12)
                self.assertAlmostEqual(np.dot(low, high), 0.0, places=12)
                for shift in range(2, len(low), 2):
                    self.assertAlmostEqual(np.dot(low[shift:], low[:-shift]), 0.0, places=12)

    def test_transform_conserves_energy(self):
        """Keep the energy of an even-length signal in its approximation and detail coefficients."""
        for name in ("db1", "db4", "db10"):
            low, high = _filters(name)
            approx, detail = dwt_step(X[:256], low, high)
            self.assertAlmostEqual(np.dot(approx, approx) + np.dot(detail, detail), np.dot(X[:256], X[:256]))

    def test_matches_relative_energies(self):
        """Take the entropy of the detail energy of each level, relative to their sum (Rosso et al. 2001)."""
        low, high = _filters("db2")
        approx, energies = X, []
        for _ in range(5):
            approx, detail = dwt_step(approx, low, high)
            energies.append(np.dot(detail, detail))
        energies = np.array(energies)
        self.assertAlmostEqual(pe.wavelet_entropy(X, wavelet="db2", levels=5), _entropy_bits(energies), places=12)
        self.assertAlmostEqual(
            pe.wavelet_entropy(X, wavelet="db2", levels=5, normalize=True),
            _entropy_bits(energies) / math.log2(5),
            places=12,
        )

    def test_haar_example(self):
        """Put all the detail energy of an alternating series in the first Haar level."""
        x = np.tile([1.0, -1.0], 64)
        self.assertEqual(pe.wavelet_entropy(x, wavelet="db1"), 0.0)

    def test_constant_float_series(self):
        """Give every detail band zero energy for a constant series."""
        x = np.full(256, 0.1)
        for wavelet in DAUBECHIES:
            with self.subTest(wavelet=wavelet):
                self.assertEqual(pe.wavelet_entropy(x, wavelet=wavelet), 0.0)

    def test_validation(self):
        """Reject unknown wavelets and too many levels."""
        self.assertRaises(ValueError, pe.wavelet_entropy, X, wavelet="sym4")
        self.assertRaises(InsufficientDataError, pe.wavelet_entropy, X, wavelet="db4", levels=50)
        self.assertRaises(ValueError, pe.wavelet_entropy, X, wavelet="db4", levels=1)
        self.assertRaises(InsufficientDataError, pe.wavelet_entropy, X[:10], wavelet="db10")
        with self.assertRaisesRegex(ValueError, "levels must be"):
            pe.wavelet_entropy([1.0], wavelet="db10", levels=1)


if __name__ == "__main__":
    unittest.main()
