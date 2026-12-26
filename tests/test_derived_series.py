"""The multiscale procedures apply a measure to derived series: averages, variances and differences of the original."""

import unittest
import warnings
from dataclasses import dataclass
from functools import partial

import numpy as np

import pyentrp as pe

MEASURES = (
    pe.Measure(pe.TemplateMatching(), pe.entropy_rate),
    pe.Measure(pe.TemplatewiseMatching(), pe.entropy_rate),
    pe.Measure(pe.FuzzyTemplateMatching(), pe.entropy_rate),
    pe.Measure(pe.PowerSpectrum(), pe.shannon),
    pe.Measure(pe.OrdinalPatterns(), pe.shannon),
    pe.Measure(pe.OrdinalPatterns(order=2, weights=pe.VarianceWeights()), pe.shannon),
    pe.Measure(pe.OrdinalPatterns(weights=pe.AmplitudeWeights()), pe.shannon),
    pe.Measure(pe.OrdinalPatterns(), pe.jensen_shannon_complexity),
    pe.Measure(pe.DispersionPatterns(), pe.shannon),
    pe.Measure(pe.DispersionPatterns(), pe.disequilibrium),
)


def grid(method, n):
    return {"depth": n} if method is pe.hierarchical else {"scales": range(1, n + 1)}


X = np.random.default_rng(5).standard_normal(1024)
SCALED = (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale)
DISPERSION_CASES = (
    pe.Measure(pe.DispersionPatterns(), pe.shannon),
    pe.Measure(pe.DispersionPatterns(mapping="linear"), pe.shannon),
    pe.Measure(pe.DispersionPatterns(m=2, fluctuation=True), pe.shannon),
    pe.Measure(pe.DispersionPatterns(classes=4, m=2), pe.disequilibrium),
)


class TestDispersionMapping(unittest.TestCase):
    def test_hierarchical_ignores_a_constant_offset(self):
        """Center the classes of difference nodes on zero, where a constant offset cancels."""
        for measure in DISPERSION_CASES:
            expected = pe.hierarchical(X, measure=measure, depth=3)
            for offset in (5.0, -100.0):
                with self.subTest(measure=measure, offset=offset):
                    result = pe.hierarchical(X + offset, measure=measure, depth=3)
                    np.testing.assert_allclose(result, expected, atol=1e-2)

    def test_hierarchical_difference_nodes_keep_the_original_spread(self):
        """Map a difference node as a series with mean 0 and the original standard deviation."""
        x = X - np.mean(X)
        node = (x[0::2] - x[1::2]) / 2
        boundary = np.std(x) * 0.4307272992954576  # upper tercile of the standard normal distribution
        classes = 1 + (node >= -boundary).astype(int) + (node >= boundary)
        _, counts = np.unique(classes, return_counts=True)
        p = counts / counts.sum()
        result = pe.hierarchical(x, measure=pe.Measure(pe.DispersionPatterns(classes=3, m=1), pe.shannon), depth=2)
        self.assertAlmostEqual(result[2], float(-np.sum(p * np.log2(p))), places=12)

    def test_variance_scales_ignore_offset_and_gain(self):
        """Map block variances with their own mean and spread, because their unit is not the signal's."""
        for measure in DISPERSION_CASES:
            for method in SCALED:
                expected = method(X, measure=measure, scales=range(1, 6), coarse_graining="variance")
                for offset, gain in ((4.0, 1.0), (0.0, 64.0)):
                    with self.subTest(measure=measure, method=method.__name__, offset=offset, gain=gain):
                        result = method(
                            X * gain + offset, measure=measure, scales=range(1, 6), coarse_graining="variance"
                        )
                        np.testing.assert_allclose(result, expected, atol=1e-2)

    def test_variance_scales_equal_the_measure_of_the_variances(self):
        blocks = np.var(X[: len(X) // 4 * 4].reshape(-1, 4), axis=1, ddof=1)
        for measure in DISPERSION_CASES:
            result = pe.multiscale(X, measure=measure, scales=range(1, 5), coarse_graining="variance")
            self.assertAlmostEqual(result[3], measure(blocks), places=12)


class TestSpectralFrequencies(unittest.TestCase):
    FS = 100.0
    T = np.arange(6000) / FS
    NOISE = np.random.default_rng(1).standard_normal(6000)
    SIGNAL = np.sin(2 * np.pi * 10 * T) + np.sin(2 * np.pi * 5 * T) + 0.3 * NOISE

    def test_band_keeps_its_frequencies_at_every_scale(self):
        """Divide the sampling frequency by the scale, and give NaN once the band passes the Nyquist frequency."""
        for method in (pe.multiscale, pe.composite_multiscale):
            for params in ({}, {"method": "welch", "nperseg": 512}):
                with self.subTest(method=method.__name__, params=params):
                    with self.assertWarnsRegex(RuntimeWarning, "at scale 5.*highest frequency"):
                        result = method(
                            self.SIGNAL,
                            measure=pe.Measure(pe.PowerSpectrum(fs=self.FS, band=(8, 12), **params), pe.shannon),
                            scales=range(1, 7),
                        )
                    for k in range(1, 5):
                        offsets = range(k) if method is pe.composite_multiscale else range(1)
                        expected = [
                            pe.spectral_entropy(
                                pe.coarse_grain(self.SIGNAL[j:], scale=k),
                                fs=self.FS / k,
                                band=(8, 12),
                                **params,
                            )
                            for j in offsets
                        ]
                        self.assertAlmostEqual(result[k - 1], np.mean(expected), places=12)
                    self.assertTrue(np.all(np.isnan(result[4:])))

    def test_band_works_with_variance_coarse_graining(self):
        result = pe.multiscale(
            self.SIGNAL,
            measure=pe.Measure(pe.PowerSpectrum(fs=100, band=(8, 12)), pe.shannon),
            scales=range(1, 3),
            coarse_graining="variance",
        )
        blocks = np.var(self.SIGNAL.reshape(-1, 2), axis=1, ddof=1)
        self.assertAlmostEqual(result[1], pe.spectral_entropy(blocks, fs=50, band=(8, 12)), places=12)

    def test_band_is_rejected_on_difference_nodes(self):
        """Difference nodes mirror the frequency axis: a 40 Hz tone appears at 10 Hz."""
        measure = pe.Measure(pe.PowerSpectrum(fs=self.FS, band=(8, 12)), pe.shannon)
        for signal in (self.SIGNAL, self.SIGNAL[:2]):
            with self.subTest(length=len(signal)), self.assertRaisesRegex(ValueError, "band"):
                pe.hierarchical(signal, measure=measure, depth=2)
        root = pe.hierarchical(
            self.SIGNAL, measure=pe.Measure(pe.PowerSpectrum(fs=self.FS, band=(8, 12)), pe.shannon), depth=1
        )
        self.assertEqual(root[0], pe.spectral_entropy(self.SIGNAL[:4096], fs=self.FS, band=(8, 12)))
        self.assertTrue(
            np.all(
                np.isfinite(pe.hierarchical(self.SIGNAL, measure=pe.Measure(pe.PowerSpectrum(), pe.shannon), depth=3))
            )
        )

    def test_band_is_compared_with_the_exact_nyquist_frequency(self):
        """Give NaN for a band just above the highest frequency, although it rounds down to the last FFT bin."""
        for n, scale in ((63, 3), (100, 3), (101, 2), (1000, 3), (1000, 5)):
            x = np.random.default_rng(1).standard_normal(n)
            nyquist = 0.5 / scale
            for params in ({}, {"method": "welch", "nperseg": 15}):
                with self.subTest(n=n, scale=scale, **params):
                    inside = pe.multiscale(
                        x,
                        measure=pe.Measure(pe.PowerSpectrum(band=(0, nyquist), **params), pe.shannon),
                        scales=range(1, scale + 1),
                    )
                    self.assertTrue(np.isfinite(inside[-1]))
                    with self.assertWarnsRegex(RuntimeWarning, "band goes above"):
                        above = pe.multiscale(
                            x,
                            measure=pe.Measure(pe.PowerSpectrum(band=(0, nyquist + 1e-9), **params), pe.shannon),
                            scales=range(1, scale + 1),
                        )
                    self.assertTrue(np.isnan(above[-1]))

    def test_band_at_the_nyquist_frequency_survives_rounding(self):
        x = np.random.default_rng(1).standard_normal(400)
        for fs in (0.1, 1, 44.1, 100, 256, 1000 / 3):
            for scale in range(1, 13):
                for high in (fs / 2 / scale, fs / scale / 2, fs / (2 * scale)):
                    with self.subTest(fs=fs, scale=scale):
                        result = pe.multiscale(
                            x,
                            measure=pe.Measure(pe.PowerSpectrum(fs=fs, band=(0, high)), pe.shannon),
                            scales=range(1, scale + 1),
                        )
                        self.assertTrue(np.isfinite(result[-1]))

    def test_band_is_validated_against_the_original_sampling_frequency(self):
        for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
            with self.assertRaisesRegex(ValueError, "band must be"):
                method(
                    self.SIGNAL,
                    measure=pe.Measure(pe.PowerSpectrum(fs=self.FS, band=(8, 60)), pe.shannon),
                    **grid(method, 2),
                )


class TestHierarchicalDepth(unittest.TestCase):
    def test_levels_reaches_the_measure(self):
        """Forward `levels` to the measures that have such a parameter."""
        for measure, levels in ((pe.corrected_conditional_entropy, 4), (pe.wavelet_entropy, 3)):
            with self.subTest(measure=measure.__name__):
                result = pe.hierarchical(X, func=partial(measure, levels=levels), depth=3)
                self.assertEqual(result.shape, (7,))
                self.assertEqual(result[0], measure(X, levels=levels))
                self.assertEqual(pe.hierarchical(X, func=partial(measure, levels=levels), depth=2).shape, (3,))


class TestShortSeries(unittest.TestCase):
    def test_short_series_give_nan_and_one_warning(self):
        """Follow one rule for every measure and procedure, scale 1 and the empty series included."""
        not_poolable = (pe.TemplatewiseMatching, pe.PowerSpectrum)
        for measure in MEASURES:
            for method in (*SCALED, pe.hierarchical):
                if method is pe.refined_composite_multiscale and isinstance(measure.statistic, not_poolable):
                    continue
                for x in ([], [1.0]):
                    with self.subTest(measure=measure, method=method.__name__, n=len(x)):
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            result = method(x, measure=measure, **grid(method, 2))
                        self.assertEqual(result.shape, (3,) if method is pe.hierarchical else (2,))
                        self.assertTrue(np.all(np.isnan(result)))
                        self.assertEqual([w.category for w in caught], [RuntimeWarning])
                        self.assertEqual(caught[0].filename, __file__)

    def test_measures_still_raise_on_their_own(self):
        for measure in MEASURES:
            for x in ([], [1.0]):
                with self.subTest(measure=measure, n=len(x)):
                    self.assertRaises(ValueError, measure, x)

    def test_wrapped_measures_give_nan_for_short_scales(self):
        """Keep the valid scales when a lambda hides which measure is computed."""
        x = X[:40]
        for measure in (pe.fuzzy_entropy, pe.approximate_entropy, pe.permutation_entropy):
            with self.subTest(measure=measure.__name__):
                with self.assertWarns(RuntimeWarning):
                    result = pe.multiscale(x, func=lambda y, f=measure: f(y), scales=range(1, 21))
                self.assertTrue(np.all(np.isfinite(result[:5])))
                self.assertTrue(np.isnan(result[-1]))


class TestCallables(unittest.TestCase):
    def test_measure_cannot_change_the_series(self):
        """Give each call its own copy, so in-place work stays inside the measure."""

        def spread_in_place(y):
            y -= np.mean(y)
            y *= 2.0
            return float(np.max(np.abs(y)))

        def spread(y):
            return float(np.max(np.abs((y - np.mean(y)) * 2.0)))

        for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
            with self.subTest(method=method.__name__):
                x = X + 3.0
                result = method(x, func=spread_in_place, **grid(method, 3))
                np.testing.assert_array_equal(x, X + 3.0)
                np.testing.assert_array_equal(result, method(x, func=spread, **grid(method, 3)))

    def test_a_callback_can_choose_its_arithmetic_dtype(self):
        x = np.array([-30000, 25723, 100, 200], dtype=np.int16)

        def spread(series):
            return np.ptp(series.astype(np.float64))

        for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
            with self.subTest(method=method.__name__):
                self.assertEqual(method(x, func=spread, **grid(method, 1))[0], 55723.0)
                self.assertEqual(method(x, func=lambda s: s.dtype == np.int16, **grid(method, 1))[0], 1.0)

    def test_callable_that_is_not_hashable(self):
        """Accept a frozen dataclass with an array: it has a hash method, which fails."""

        @dataclass(frozen=True)
        class WeightedMean:
            weights: np.ndarray

            def __call__(self, series):
                return float(np.average(series, weights=self.weights[: len(series)]))

        measure = WeightedMean(np.ones(4))
        self.assertRaises(TypeError, hash, measure)
        for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
            with self.subTest(method=method.__name__):
                self.assertEqual(method([1.0, 2.0, 3.0, 4.0], func=measure, **grid(method, 1))[0], 2.5)

    def test_partial_and_lambda_have_the_same_local_defaults(self):
        """A callback always sees the local series, including its local spread."""
        for measure, params in (
            (pe.sample_entropy, {"m": 1}),
            (pe.fuzzy_entropy, {"m": 2}),
            (pe.dispersion_entropy, {"classes": 6, "m": 2}),
        ):
            for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
                with self.subTest(measure=measure.__name__, method=method.__name__):
                    expected = method(X[:300], func=lambda y, f=measure, kw=params: f(y, **kw), **grid(method, 3))
                    np.testing.assert_array_equal(
                        method(X[:300], func=partial(measure, **params), **grid(method, 3)), expected
                    )

    def test_call_keywords_override_a_partial(self):
        nested = partial(partial(pe.permutation_entropy, order=4), delay=2)
        np.testing.assert_array_equal(
            pe.multiscale(X, func=partial(nested, order=3), scales=range(1, 3)),
            pe.multiscale(X, measure=pe.Measure(pe.OrdinalPatterns(order=3, delay=2), pe.shannon), scales=range(1, 3)),
        )


if __name__ == "__main__":
    unittest.main()
