import unittest
import warnings

import numpy as np

import pyentrp as pe

X = np.random.default_rng(17).standard_normal(1000)
R = 0.2 * float(np.std(X))
METHODS = (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale)


def _variance_blocks(x, k):
    b = len(x) // k
    return np.array([np.var(x[i * k : (i + 1) * k], ddof=1) for i in range(b)])


class TestVarianceCoarseGraining(unittest.TestCase):
    def test_large_constant_blocks_preserve_units(self):
        """Avoid overflow in the sum of identical finite samples."""
        x = np.full(18, 1.2e308)
        with np.errstate(over="raise", invalid="raise"):
            np.testing.assert_array_equal(pe.coarse_grain(x, scale=2), x[::2])
            np.testing.assert_array_equal(pe.coarse_grain(x, scale=3), x[::3])
            for method in METHODS:
                result = method(
                    x,
                    measure=pe.Measure(pe.TemplateMatching(m=1, tolerance=1.0), pe.entropy_rate),
                    scales=range(1, 4),
                    coarse_graining="variance",
                )
                np.testing.assert_array_equal(result[1:], [0.0, 0.0])

    def test_linear_mapping_saturates_before_integer_conversion(self):
        x = [0, 1e20, 0, 0, 0, 0, 0, 1e20]
        result = pe.multiscale(
            x,
            measure=pe.Measure(pe.DispersionPatterns(m=1, mapping="linear"), pe.shannon),
            scales=range(1, 3),
            coarse_graining="variance",
        )
        self.assertEqual(result[1], 1.0)

    def test_unhashable_measure(self):
        class Maximum:
            __hash__ = None

            def __call__(self, values):
                return np.max(values)

        for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
            np.testing.assert_array_equal(
                method(X, func=Maximum(), **({"depth": 2} if method is pe.hierarchical else {"scales": [1, 2]})),
                method(X, func=np.max, **({"depth": 2} if method is pe.hierarchical else {"scales": [1, 2]})),
            )

    def test_multiscale_uses_unbiased_block_variances(self):
        """Apply the measure to the unbiased variances of the blocks (Costa & Goldberger 2015)."""
        res = pe.multiscale(
            X,
            measure=pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon),
            scales=range(1, 6),
            coarse_graining="variance",
        )
        self.assertTrue(np.isnan(res[0]))  # the variance of one sample is undefined
        expected = [pe.permutation_entropy(_variance_blocks(X, k), order=3) for k in range(2, 6)]
        np.testing.assert_allclose(res[1:], expected, rtol=1e-12)

    def test_composite_averages_offset_variance_series(self):
        """Average over the k variance-coarse-grained series with offsets 0 to k - 1 at scale k."""
        res = pe.composite_multiscale(
            X,
            measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=0.05), pe.entropy_rate),
            scales=range(1, 5),
            coarse_graining="variance",
        )
        expected = [
            np.mean([pe.sample_entropy(_variance_blocks(X[j:], k), m=2, tolerance=0.05) for j in range(k)])
            for k in range(2, 5)
        ]
        np.testing.assert_allclose(res[1:], expected, rtol=1e-12)

    def test_refined_and_mean_default(self):
        """Work with refined composite, and keep the mean as the default."""
        res = pe.refined_composite_multiscale(
            X,
            measure=pe.Measure(pe.DispersionPatterns(classes=4), pe.shannon),
            scales=range(1, 4),
            coarse_graining="variance",
        )
        self.assertTrue(np.isnan(res[0]) and np.all(np.isfinite(res[1:])))
        for method in METHODS:
            np.testing.assert_array_equal(
                method(X, measure=pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon), scales=range(1, 4)),
                method(
                    X,
                    measure=pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon),
                    scales=range(1, 4),
                    coarse_graining="mean",
                ),
            )

    def test_equal_variances_of_whole_numbers_are_equal(self):
        """Order the variances of whole numbers by their exact values, not by rounding errors."""
        blocks = np.array([(0, 1, 3), (0, 3, 1)])[np.random.default_rng(3).integers(0, 2, 300)].ravel()
        for x in (blocks, blocks.astype(float)):
            np.testing.assert_array_equal(pe.coarse_grain(x, scale=3, method="variance"), 7 / 3)
            result = pe.multiscale(
                x, measure=pe.compositions.permutation_entropy(), scales=[3], coarse_graining="variance"
            )
            np.testing.assert_array_equal(result, [0.0])

    def test_variances_outside_float64_raise(self):
        """Refuse variances that overflow to inf or underflow to 0, instead of computing on them."""
        measure = pe.compositions.permutation_entropy()
        for scale in (1e160, 1e-170):
            with self.subTest(scale=scale), np.errstate(over="raise"):
                self.assertRaisesRegex(ValueError, "Rescale", pe.coarse_grain, X * scale, scale=2, method="variance")
                for method in METHODS[:2]:
                    self.assertRaisesRegex(
                        ValueError,
                        "Rescale",
                        method,
                        X * scale,
                        measure=measure,
                        scales=[2, 3],
                        coarse_graining="variance",
                    )
        np.testing.assert_array_equal(pe.coarse_grain([1.0], scale=2, method="variance"), [])

    def test_validation(self):
        """Reject unknown coarse-graining methods."""
        for method in METHODS:
            self.assertRaises(
                ValueError,
                method,
                X,
                measure=pe.Measure(pe.OrdinalPatterns(), pe.shannon),
                scales=range(1, 4),
                coarse_graining="median",
            )


class TestHierarchical(unittest.TestCase):
    def _nodes(self, x, levels):
        n = 1
        while n * 2 <= len(x):
            n *= 2
        nodes = [np.asarray(x[:n], dtype=float)]
        for k in range(2 ** (levels - 1) - 1):
            p = nodes[k]
            nodes += [(p[0::2] + p[1::2]) / 2, (p[0::2] - p[1::2]) / 2]
        return nodes

    def test_matches_tree_definition(self):
        """Apply the measure to every node: averages and half differences of consecutive pairs (Jiang et al. 2011)."""
        res = pe.hierarchical(X, measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=R), pe.entropy_rate), depth=3)
        expected = [pe.sample_entropy(node, m=2, tolerance=R) for node in self._nodes(X, 3)]
        self.assertEqual(len(res), 7)
        np.testing.assert_allclose(res, expected, rtol=1e-12)

    def test_root_is_the_series_cut_to_a_power_of_two(self):
        """Use the first 512 of 1000 samples at the root, and any callable as the measure."""
        res = pe.hierarchical(X, func=np.std, depth=1)
        self.assertEqual(res[0], np.std(X[:512]))

    def test_root_preserves_integer_comparisons(self):
        x = np.array([2**53 + 1, 2**53, 2**53 + 1, 2**53])
        expected = pe.permutation_entropy(x, order=2)
        self.assertNotEqual(expected, pe.permutation_entropy(x.astype(float), order=2))
        for method in (pe.multiscale, pe.composite_multiscale, pe.hierarchical):
            self.assertEqual(
                method(
                    x,
                    measure=pe.Measure(pe.OrdinalPatterns(order=2), pe.shannon),
                    **({"depth": 1} if method is pe.hierarchical else {"scales": [1]}),
                )[0],
                expected,
            )

    def test_children_avoid_overflow_on_extreme_finite_samples(self):
        limit = np.finfo(float).max
        with np.errstate(over="raise"):
            result = pe.hierarchical([limit, -limit, limit, limit], func=np.max, depth=np.int64(2))
        np.testing.assert_array_equal(result, [limit, limit, limit])

    def test_children_preserve_subnormal_samples(self):
        tiny = np.nextafter(0.0, 1.0)
        result = pe.hierarchical([tiny, tiny], func=np.max, depth=2)
        np.testing.assert_array_equal(result, [tiny, tiny, 0.0])

    def test_short_nodes_give_nan(self):
        """Give NaN with one warning once the nodes are too short."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = pe.hierarchical(X[:64], measure=pe.Measure(pe.OrdinalPatterns(order=5), pe.shannon), depth=6)
        self.assertEqual(sum("level" in str(w.message) for w in caught), 1)
        self.assertTrue(np.isnan(res[-1]) and np.isfinite(res[0]))

    def test_builtin_callable_gives_nan_for_short_nodes(self):
        x = np.arange(32)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = pe.hierarchical(x, func=pe.wavelet_entropy, depth=7)
        self.assertEqual(result.shape, (127,))
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertEqual(caught[0].filename, __file__)
        self.assertIn("at level 2: time_series is too short for 2 levels", str(caught[0].message))
        self.assertEqual(result[0], pe.wavelet_entropy(x))
        self.assertTrue(np.all(np.isnan(result[1:])))

    def test_validation(self):
        """Reject a depth below 1 or not an integer."""
        measure = pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate)
        self.assertRaises(ValueError, pe.hierarchical, X, measure=measure, depth=0)
        self.assertRaises(TypeError, pe.hierarchical, X, measure=measure, depth=2.0)
        self.assertRaises(ValueError, pe.hierarchical, X, measure=measure, depth=21)
        self.assertRaises(ValueError, pe.hierarchical, X, measure=measure, depth=70)


if __name__ == "__main__":
    unittest.main()
