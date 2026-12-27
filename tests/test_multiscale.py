import itertools
import math
import unittest
import warnings
from collections import defaultdict
from functools import partial
from statistics import NormalDist

import numpy as np

import pyentrp as pe

X = np.random.default_rng(3).standard_normal(240)
R = 0.2 * float(np.std(X))
METHODS = (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale)

# Named functions, the measures that compose them, and settings of both
MEASURE_CASES = (
    (pe.sample_entropy, pe.Measure(pe.TemplateMatching(m=2, tolerance=R), pe.entropy_rate), {"m": 2, "tolerance": R}),
    (
        pe.fuzzy_entropy,
        pe.Measure(pe.FuzzyTemplateMatching(m=2, tolerance=R), pe.entropy_rate),
        {"m": 2, "tolerance": R},
    ),
    (pe.permutation_entropy, pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon), {"order": 3}),
    (
        pe.weighted_permutation_entropy,
        pe.Measure(
            pe.OrdinalPatterns(order=3, delay=2, weights=pe.VarianceWeights()), partial(pe.shannon, normalize=True)
        ),
        {"order": 3, "delay": 2, "normalize": True},
    ),
    (
        pe.dispersion_entropy,
        pe.Measure(pe.DispersionPatterns(classes=4, m=2), pe.shannon),
        {"classes": 4, "m": 2},
    ),
    (
        pe.dispersion_entropy,
        pe.Measure(pe.DispersionPatterns(mapping="linear"), pe.shannon),
        {"mapping": "linear"},
    ),
)


def _shifts(x, k):
    return [pe.coarse_grain(x[j:], scale=k) for j in range(k)]


def _entropy_bits(p):
    p = np.asarray([v for v in p if v > 0])
    return float(-np.sum(p * np.log2(p)))


def _averaged_pattern_entropy(series_list, patterns_of):
    """Average the pattern distributions of several series, then take the entropy (RCMPE, RCMDE)."""
    avg = defaultdict(float)
    for s in series_list:
        patterns = patterns_of(s)
        for pat in patterns:
            avg[pat] += 1 / len(patterns) / len(series_list)
    return _entropy_bits(avg.values())


def _ordinal_patterns(s, order, delay):
    n = len(s) - (order - 1) * delay
    return [tuple(np.argsort(s[i : i + order * delay : delay], kind="stable")) for i in range(n)]


class TestScaleOne(unittest.TestCase):
    def test_all_methods_equal_the_measure_at_scale_one(self):
        """Give exactly the single-scale value at scale 1, for every measure and procedure."""
        for function, measure, params in MEASURE_CASES:
            expected = function(X, **params)
            for method in METHODS:
                with self.subTest(measure=measure, method=method.__name__):
                    self.assertEqual(method(X, measure=measure, scales=[1])[0], expected)


class TestAgainstReferences(unittest.TestCase):
    def test_multiscale_applies_the_measure_to_each_coarse_series(self):
        """Apply the measure to the coarse-grained series at each scale."""
        for function, measure, params in MEASURE_CASES[:4]:
            with self.subTest(measure=measure):
                expected = [function(pe.coarse_grain(X, scale=k), **params) for k in (1, 2, 3)]
                np.testing.assert_allclose(pe.multiscale(X, measure=measure, scales=range(1, 4)), expected, rtol=1e-12)

    def test_composite_averages_all_offsets(self):
        """Average the measure over the k coarse-grained series with offsets 0 to k - 1 at scale k."""
        for function, measure, params in MEASURE_CASES[:4]:
            with self.subTest(measure=measure):
                expected = [np.mean([function(s, **params) for s in _shifts(X, k)]) for k in (1, 2, 3, 4)]
                np.testing.assert_allclose(
                    pe.composite_multiscale(X, measure=measure, scales=range(1, 5)), expected, rtol=1e-12
                )

    def test_refined_permutation_averages_pattern_probabilities(self):
        """Average the ordinal pattern distributions of the offsets, then take the entropy (RCMPE)."""
        x = X[:101]  # odd length: the offsets give different numbers of windows
        got = pe.refined_composite_multiscale(
            x, measure=pe.Measure(pe.OrdinalPatterns(order=3, delay=2), pe.shannon), scales=range(1, 5)
        )
        expected = [_averaged_pattern_entropy(_shifts(x, k), lambda s: _ordinal_patterns(s, 3, 2)) for k in range(1, 5)]
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_refined_dispersion_uses_the_original_mapping(self):
        """Map every offset with the mean and std of the original series, average the distributions (RCMDE)."""
        x = X[:101]
        mu, sigma, classes = np.mean(x), np.std(x), 4
        normal = NormalDist(mu, sigma)

        def patterns(s):
            z = [min(math.floor(classes * normal.cdf(v)) + 1, classes) for v in s]
            return [tuple(z[i : i + 2]) for i in range(len(z) - 1)]

        got = pe.refined_composite_multiscale(
            x, measure=pe.Measure(pe.DispersionPatterns(classes=classes, m=2), pe.shannon), scales=range(1, 5)
        )
        expected = [_averaged_pattern_entropy(_shifts(x, k), patterns) for k in range(1, 5)]
        np.testing.assert_allclose(got, expected, rtol=1e-12)

    def test_multiscale_dispersion_keeps_the_original_mapping(self):
        """Keep the original series' mapping at every scale, unlike dispersion_entropy of the coarse series."""
        coarse = pe.coarse_grain(X, scale=3)
        own = pe.dispersion_entropy(coarse, classes=4, m=2)
        self.assertNotEqual(
            pe.multiscale(X, measure=pe.Measure(pe.DispersionPatterns(classes=4, m=2), pe.shannon), scales=[3])[0],
            own,
        )

    def test_refined_fuzzy_sums_similarities(self):
        """Use log(sum phi_m / sum phi_m+1) over the offsets (RCMFE)."""
        x = X[:90]

        def phi(s, length):
            count = len(s) - 2
            vectors = [s[i : i + length] - np.mean(s[i : i + length]) for i in range(count)]
            pairs = list(itertools.combinations(vectors, 2))
            return sum(math.exp(-((np.max(np.abs(a - b)) / R) ** 2)) for a, b in pairs) / len(pairs)

        expected = [
            math.log(sum(phi(s, 2) for s in _shifts(x, k)) / sum(phi(s, 3) for s in _shifts(x, k))) for k in (1, 2, 3)
        ]
        got = pe.refined_composite_multiscale(
            x, measure=pe.Measure(pe.FuzzyTemplateMatching(m=2, tolerance=R), pe.entropy_rate), scales=range(1, 4)
        )
        np.testing.assert_allclose(got, expected, rtol=1e-10)


class TestEdgeCases(unittest.TestCase):
    def test_custom_callable(self):
        """Accept any function of a series as func of multiscale and composite."""

        def spread(s, factor=1.0):
            return factor * float(np.ptp(s))

        np.testing.assert_allclose(
            pe.multiscale(X, func=partial(spread, factor=2.0), scales=range(1, 4)),
            [2.0 * np.ptp(pe.coarse_grain(X, scale=k)) for k in (1, 2, 3)],
        )
        self.assertEqual(pe.composite_multiscale(X, func=spread, scales=[1, 2]).shape, (2,))

    def test_too_short_scales_give_nan_with_one_warning_at_the_call_site(self):
        """Return NaN from the first scale that is too short, with a single warning."""
        x = X[:30]
        for method in METHODS:
            with self.subTest(method=method.__name__):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    res = method(x, measure=pe.Measure(pe.OrdinalPatterns(order=4), pe.shannon), scales=range(1, 13))
                too_short = [w for w in caught if "shorter than" in str(w.message)]
                self.assertEqual(len(too_short), 1)
                self.assertEqual(too_short[0].filename, __file__)
                self.assertTrue(np.all(np.isnan(res[10:])))
                self.assertTrue(np.all(np.isfinite(res[:6])))

    def test_wrapped_callables_give_nan_for_short_scales(self):
        x = np.arange(32)
        cases = (
            (pe.bubble_entropy, {"m": 3}, 8, 6),
            (pe.cosine_similarity_entropy, {}, 10, 8),
            (pe.corrected_conditional_entropy, {}, 16, 11),
            (pe.distribution_entropy, {}, 10, 8),
            (pe.range_entropy, {}, 8, 6),
            (pe.slope_entropy, {}, 10, 8),
            (pe.spectral_entropy, {}, 16, 11),
            (pe.svd_entropy, {}, 10, 8),
            (pe.wavelet_entropy, {}, 1, 1),
        )
        for measure, params, ordinary, composite in cases:
            for method, count in ((pe.multiscale, ordinary), (pe.composite_multiscale, composite)):
                with self.subTest(method=method.__name__, measure=measure.__name__):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        selected = (
                            {"measure": pe.Measure(pe.PowerSpectrum(), pe.shannon)}
                            if measure is pe.spectral_entropy
                            else {"func": partial(measure, **params)}
                        )
                        result = method(x, scales=range(1, 36), **selected)
                    self.assertEqual(result.shape, (35,))
                    self.assertEqual(len(caught), 1)
                    self.assertIs(caught[0].category, RuntimeWarning)
                    self.assertEqual(caught[0].filename, __file__)
                    self.assertRegex(str(caught[0].message), rf"(at|from) scale {count + 1}\b")
                    self.assertEqual(result[0], measure(x, **params))
                    self.assertTrue(np.all(np.isfinite(result[:count])))
                    self.assertTrue(np.all(np.isnan(result[count:])))

    def test_band_can_have_enough_frequencies_again_at_a_later_scale(self):
        x = np.arange(20)
        band = (0.05, 0.1)
        with self.assertWarnsRegex(RuntimeWarning, "at scale 3: band holds fewer than two frequencies"):
            result = pe.multiscale(x, measure=pe.Measure(pe.PowerSpectrum(band=band), pe.shannon), scales=range(1, 5))
        self.assertTrue(np.isnan(result[2]))
        for k in (1, 2, 4):
            coarse = pe.coarse_grain(x, scale=k)
            self.assertEqual(result[k - 1], pe.spectral_entropy(coarse, fs=1 / k, band=band))

    def test_callable_errors_propagate_even_when_the_series_is_short(self):
        def custom(s):
            if len(s) < 3:
                raise ValueError("custom measure needs three samples")
            return 0.0

        for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "custom measure needs three samples"):
                    grid = {"depth": 2} if method is pe.hierarchical else {"scales": [1, 2]}
                    method([1, 2, 3, 4], func=custom, **grid)
                with self.assertRaisesRegex(ValueError, "bins must be"):
                    method([1], func=partial(pe.distribution_entropy, bins=1), **grid)

    def test_values_are_checked_before_any_scale(self):
        """Reject a non-finite series even if every scale would be too short."""
        for method in METHODS:
            with self.subTest(method=method.__name__):
                with self.assertRaises(ValueError):
                    method([1.0, np.nan, 2.0], measure=pe.Measure(pe.OrdinalPatterns(), pe.shannon), scales=[20])

    def test_series_too_short_for_sample_entropy(self):
        """Give NaN with a warning from scale 1 on, for every procedure."""
        for method in METHODS:
            with self.subTest(method=method.__name__):
                with self.assertWarnsRegex(RuntimeWarning, "shorter than 4 samples at scale 1"):
                    res = method(
                        [1.0, 2.0, 3.0], measure=pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate), scales=[1, 2]
                    )
                self.assertTrue(np.all(np.isnan(res)))

    def test_integer_input_stays_exact(self):
        """Compare large integers exactly at scale 1."""
        big = [2**53, 2**53 + 1, 2**53, 2**53 + 1, 2**53 + 3, 2**53 + 2]
        for method in METHODS:
            self.assertEqual(
                method(big, measure=pe.Measure(pe.OrdinalPatterns(order=2), pe.shannon), scales=[1])[0],
                pe.permutation_entropy(big, order=2),
            )

    def test_linear_mapping_of_block_means_below_the_minimum(self):
        """Keep class labels in range when a block mean rounds to just below the original minimum."""
        x = np.array([0.7] * 3 + [1.0, 2.0, 0.7, 0.7, 0.7, 5.0])
        self.assertLess(np.mean(x[:3]), x.min())
        for method in METHODS:
            res = method(
                x,
                measure=pe.Measure(pe.DispersionPatterns(classes=3, m=1, mapping="linear"), pe.shannon),
                scales=range(1, 4),
            )
            self.assertTrue(np.all(np.isfinite(res)))

    def test_constant_weighted_offsets_are_skipped(self):
        """Give 0.0, like the single-scale measure, when no window has any weight."""
        res = pe.refined_composite_multiscale(
            np.ones(50),
            measure=pe.Measure(pe.OrdinalPatterns(order=3, weights=pe.VarianceWeights()), pe.shannon),
            scales=range(1, 4),
        )
        np.testing.assert_array_equal(res, [0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
