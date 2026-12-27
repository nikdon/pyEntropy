import itertools
import math
import unittest
from collections import Counter
from functools import partial

import numpy as np

import pyentrp as pe

RNG = np.random.default_rng(5)
X = RNG.standard_normal(400)
TIES = RNG.integers(0, 3, 300)


def _patterns(x, order, delay):
    n = len(x) - (order - 1) * delay
    return [tuple(np.argsort(x[i : i + order * delay : delay], kind="stable")) for i in range(n)]


def _distribution(x, order, delay, weights=None):
    pats = _patterns(x, order, delay)
    weights = np.ones(len(pats)) if weights is None else weights
    mass = Counter()
    for pat, w in zip(pats, weights, strict=True):
        mass[pat] += w
    total = sum(mass.values())
    return {pat: w / total for pat, w in mass.items() if w > 0}


def _full_probabilities(x, order, delay):
    dist = _distribution(x, order, delay)
    return np.array([dist.get(perm, 0.0) for perm in itertools.permutations(range(order))])


class TestGeneralizedPermutationEntropy(unittest.TestCase):
    def test_half_precision_q(self):
        for kind in ("renyi", "tsallis"):
            result = getattr(pe, kind)(
                pe.compute_statistic([0, 1, 0], pe.OrdinalPatterns(order=2)), q=np.float16(0.0002), normalize=True
            )
            self.assertAlmostEqual(result, 1.0, places=12)

    def test_renyi_and_tsallis_match_their_definitions(self):
        """Compute Renyi and Tsallis entropies of the ordinal distribution, plain and normalized."""
        for order, q in ((3, 0.5), (3, 2.0), (4, 3.0)):
            p = np.array(list(_distribution(X, order, 1).values()))
            n_states = math.factorial(order)
            renyi = math.log2(np.sum(p**q)) / (1 - q)
            tsallis = (1 - np.sum(p**q)) / (q - 1)
            with self.subTest(order=order, q=q):
                self.assertAlmostEqual(
                    pe.renyi(pe.compute_statistic(X, pe.OrdinalPatterns(order=order)), q=q), renyi, places=12
                )
                self.assertAlmostEqual(
                    pe.tsallis(pe.compute_statistic(X, pe.OrdinalPatterns(order=order)), q=q), tsallis, places=12
                )
                self.assertAlmostEqual(
                    pe.renyi(pe.compute_statistic(X, pe.OrdinalPatterns(order=order)), q=q, normalize=True),
                    renyi / math.log2(n_states),
                    places=12,
                )
                self.assertAlmostEqual(
                    pe.tsallis(pe.compute_statistic(X, pe.OrdinalPatterns(order=order)), q=q, normalize=True),
                    tsallis / ((1 - n_states ** (1 - q)) / (q - 1)),
                    places=12,
                )

    def test_entropy_near_q_one(self):
        """Approach Shannon in bits for Renyi and in natural units for Tsallis."""
        shannon = pe.permutation_entropy(X)
        normalized = pe.permutation_entropy(X, normalize=True)
        for q in (math.nextafter(1.0, 0.0), math.nextafter(1.0, 2.0)):
            with self.subTest(q=q):
                self.assertAlmostEqual(pe.renyi(pe.compute_statistic(X, pe.OrdinalPatterns()), q=q), shannon, places=12)
                self.assertAlmostEqual(
                    pe.tsallis(pe.compute_statistic(X, pe.OrdinalPatterns()), q=q), shannon * math.log(2), places=12
                )
                for kind in ("renyi", "tsallis"):
                    self.assertAlmostEqual(
                        getattr(pe, kind)(pe.compute_statistic(X, pe.OrdinalPatterns()), q=q, normalize=True),
                        normalized,
                        places=12,
                    )

    def test_entropy_at_large_q(self):
        """Keep the largest probability's contribution when the probability powers underflow."""
        x = [0, 1, 0, 1]  # order 2 probabilities are 2/3 and 1/3
        q = 2048.0
        renyi = q / (q - 1.0) * math.log2(1.5)  # the factor 1 + 2**-q rounds to 1
        self.assertAlmostEqual(pe.renyi(pe.compute_statistic(x, pe.OrdinalPatterns(order=2)), q=q), renyi, places=12)
        self.assertAlmostEqual(
            pe.tsallis(pe.compute_statistic(x, pe.OrdinalPatterns(order=2)), q=q), 1.0 / (q - 1.0), places=12
        )
        self.assertEqual(pe.tsallis(pe.compute_statistic(x, pe.OrdinalPatterns(order=2)), q=q, normalize=True), 1.0)

    def test_shannon_is_the_default(self):
        """Keep the Shannon permutation entropy unchanged."""
        self.assertEqual(
            pe.permutation_entropy(X, order=4), pe.shannon(pe.compute_statistic(X, pe.OrdinalPatterns(order=4)))
        )

    def test_rejects_bad_q(self):
        """Reject q <= 0, q == 1 and non-finite q."""
        for q in (0.0, -1.0, 1.0, float("nan"), float("inf")):
            self.assertRaises(
                ValueError,
                pe.renyi,
                pe.compute_statistic(X, pe.OrdinalPatterns(order=3, weights=pe.VarianceWeights())),
                q=q,
            )


class TestAmplitudeAwarePermutationEntropy(unittest.TestCase):
    def test_extreme_weights(self):
        for measure in (pe.amplitude_aware_permutation_entropy, pe.weighted_permutation_entropy):
            for x in (np.array([1, -1, 1, -1]), np.array([0, 1, 0, 1, 0])):
                for scale in (1e-200, 1e308):
                    self.assertAlmostEqual(measure(x * scale, order=2), measure(x, order=2))

    def test_weights_preserve_differences_across_delayed_windows(self):
        for order in (2, 3):
            for measure, magnitude, kwargs in (
                (pe.weighted_permutation_entropy, 1.0, {}),
                (pe.amplitude_aware_permutation_entropy, 1e-200, {"amplitude": 0.0}),
            ):
                with self.subTest(order=order, measure=measure.__name__):
                    x = [1e200, magnitude, 1e200, -magnitude] * 2
                    expected = 0.9182958340544896 if order == 2 else 1.0
                    self.assertAlmostEqual(measure(x, order=order, delay=2, **kwargs), expected, places=12)

    def test_subnormal_weight_normalizes_without_warnings(self):
        x = [0, 1e-322, -1e-322] + [1.0] * 60
        entropy = pe.amplitude_aware_permutation_entropy(x, order=3, amplitude=1.0)
        self.assertTrue(math.isfinite(entropy))
        self.assertGreater(entropy, 0.0)

    def _reference(self, x, order, delay, amplitude):
        x = np.asarray(x, dtype=float)
        n = len(x) - (order - 1) * delay
        weights = []
        for i in range(n):
            w = x[i : i + order * delay : delay]
            step = np.abs(np.diff(w)).sum() / (order - 1) if order > 1 else 0.0
            weights.append(amplitude * np.abs(w).mean() + (1 - amplitude) * step)
        p = np.array(list(_distribution(x, order, delay, np.array(weights)).values()))
        return float(-np.sum(p * np.log2(p)))

    def test_matches_definition(self):
        """Weight each window by A * mean |x| + (1 - A) * mean |step| (Azami & Escudero 2016)."""
        for order, delay, amplitude in ((3, 1, 0.5), (4, 2, 0.0), (3, 1, 1.0), (5, 1, 0.3)):
            with self.subTest(order=order, delay=delay, amplitude=amplitude):
                self.assertAlmostEqual(
                    pe.amplitude_aware_permutation_entropy(X, order=order, delay=delay, amplitude=amplitude),
                    self._reference(X, order, delay, amplitude),
                    places=12,
                )

    def test_ties_and_zeros(self):
        """Rank ties by position and give 0.0 when every weight is zero."""
        self.assertAlmostEqual(
            pe.amplitude_aware_permutation_entropy(TIES, order=3), self._reference(TIES, 3, 1, 0.5), places=12
        )
        self.assertEqual(pe.amplitude_aware_permutation_entropy(np.zeros(50), order=3), 0.0)

    def test_validation(self):
        """Reject an amplitude outside [0, 1]."""
        for amplitude in (-0.1, 1.1, float("nan")):
            self.assertRaises(ValueError, pe.amplitude_aware_permutation_entropy, X, order=3, amplitude=amplitude)


class TestStatisticalComplexity(unittest.TestCase):
    def _reference(self, x, order, delay=1):
        p = _full_probabilities(x, order, delay)
        n = len(p)
        u = np.full(n, 1.0 / n)

        def shannon(d):
            d = d[d > 0]
            return float(-np.sum(d * np.log(d)))

        js = shannon((p + u) / 2) - shannon(p) / 2 - shannon(u) / 2
        q0 = -2.0 / (((n + 1) / n) * math.log(n + 1) - 2 * math.log(2 * n) + math.log(n))
        return q0 * js * shannon(p) / math.log(n)

    def test_matches_definition(self):
        """Compute Q_J * H with the Jensen-Shannon divergence over all order! patterns (Rosso et al. 2007)."""
        signals = (X, np.sin(np.arange(300) / 4), np.cumsum(X))
        for x, order in itertools.product(signals, (2, 3, 4)):
            with self.subTest(order=order):
                self.assertAlmostEqual(pe.statistical_complexity(x, order=order), self._reference(x, order), places=12)

    def test_bounds(self):
        """Give 0 for a monotonic series, near 0 for long white noise, and stay within [0, 1]."""
        self.assertEqual(pe.statistical_complexity(np.arange(100.0), order=3), 0.0)
        self.assertLess(pe.statistical_complexity(np.random.default_rng(1).standard_normal(50000), order=3), 0.01)
        self.assertTrue(0.0 <= pe.statistical_complexity(np.sin(np.arange(500) / 3), order=5) <= 1.0)

    def test_large_order_is_finite(self):
        """Stay accurate for huge pattern spaces (20! patterns)."""
        c = pe.statistical_complexity(np.random.default_rng(2).standard_normal(3000), order=20)
        self.assertTrue(np.isfinite(c) and 0.0 <= c <= 1.0)


class TestBubbleEntropy(unittest.TestCase):
    @staticmethod
    def _swaps(window):
        w = list(window)
        swaps = 0
        for i in range(len(w)):
            for j in range(len(w) - 1 - i):
                if w[j] > w[j + 1]:
                    w[j], w[j + 1] = w[j + 1], w[j]
                    swaps += 1
        return swaps

    def _reference(self, x, m, delay=1):
        def renyi2(length):
            n = len(x) - (length - 1) * delay
            counts = Counter(self._swaps(x[i : i + length * delay : delay]) for i in range(n))
            p = np.array(list(counts.values())) / n
            return -math.log(np.sum(p**2))

        return (renyi2(m + 1) - renyi2(m)) / math.log((m + 1) / (m - 1))

    def test_matches_bubble_sort(self):
        """Count bubble sort swaps and compare Renyi-2 entropies at m and m + 1 (Manis et al. 2017)."""
        for x, m, delay in ((X[:200], 2, 1), (X[:200], 5, 2), (TIES, 4, 1), (np.sin(np.arange(150) / 3), 6, 1)):
            with self.subTest(m=m, delay=delay):
                self.assertAlmostEqual(pe.bubble_entropy(x, m=m, delay=delay), self._reference(x, m, delay), places=12)

    def test_large_integers_are_compared_exactly(self):
        """Compare integers above 2**53 as integers."""
        big = np.array([2**53, 2**53 + 1, 2**53, 2**53 + 3, 2**53 + 2, 2**53 + 1] * 5, dtype=np.int64)
        self.assertAlmostEqual(pe.bubble_entropy(big, m=2), self._reference(big.tolist(), 2), places=12)

    def test_validation(self):
        """Require m >= 2 and enough samples."""
        self.assertRaises(ValueError, pe.bubble_entropy, X, m=1)
        self.assertRaises(TypeError, pe.bubble_entropy, X, m=2.0)
        self.assertRaises(ValueError, pe.bubble_entropy, [1.0, 2.0, 3.0], m=3)


class TestOrdinalMeasuresInMultiscale(unittest.TestCase):
    def test_new_measures_work_in_multiscale(self):
        """Use the new ordinal measures with all three multiscale procedures. Scale 1 is the measure itself."""
        for measure in (
            pe.Measure(pe.OrdinalPatterns(order=3, weights=pe.AmplitudeWeights()), pe.shannon),
            pe.Measure(pe.OrdinalPatterns(order=4), pe.jensen_shannon_complexity),
            pe.Measure(pe.OrdinalPatterns(order=3), partial(pe.renyi, q=2.0)),
        ):
            expected = measure(X)
            for method in (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale):
                with self.subTest(measure=measure, method=method.__name__):
                    self.assertEqual(method(X, measure=measure, scales=[1])[0], expected)

    def test_numpy_integer_dimensions(self):
        """Accept NumPy signed and unsigned integers as ordinal dimensions."""
        for measure, dimension in (
            (pe.permutation_entropy, "order"),
            (pe.weighted_permutation_entropy, "order"),
            (pe.amplitude_aware_permutation_entropy, "order"),
            (pe.statistical_complexity, "order"),
            (pe.bubble_entropy, "m"),
        ):
            for dtype in (np.int8, np.int64, np.uint64):
                with self.subTest(measure=measure.__name__, dtype=dtype):
                    self.assertEqual(
                        measure(X, **{dimension: dtype(4)}, delay=dtype(2)),
                        measure(X, **{dimension: 4}, delay=2),
                    )


def uniform_weights(x, order, delay):
    return np.ones(len(x) - (order - 1) * delay)


def first_sample_weights(x, order, delay):
    return np.abs(x[: len(x) - (order - 1) * delay])


class TestCustomWeights(unittest.TestCase):
    def test_weights_replace_the_count_of_a_window(self):
        x = [1, 3, 2, 5, 4]
        patterns = pe.OrdinalPatterns(order=2, weights=first_sample_weights)
        # the rising windows start at 1 and 2, the falling ones at 3 and 5
        np.testing.assert_allclose(pe.compute_statistic(x, patterns).probabilities, [3 / 11, 8 / 11])
        np.testing.assert_array_equal(patterns.encode(x).weights, [1, 3, 2, 5])
        np.testing.assert_allclose(patterns.encode(x).distribution().probabilities, [3 / 11, 8 / 11])

    def test_equal_weights_give_permutation_entropy_but_another_definition(self):
        x = np.random.default_rng(8).standard_normal(100)
        counted = pe.compute_statistic(x, pe.OrdinalPatterns())
        weighted = pe.compute_statistic(x, pe.OrdinalPatterns(weights=uniform_weights))
        self.assertEqual(pe.shannon(weighted), pe.permutation_entropy(x))
        self.assertEqual(weighted.kind, "weights")
        self.assertRaisesRegex(ValueError, "incompatible", pe.mean_distribution, [counted, weighted])

    def test_weights_can_be_a_list_and_cannot_change_the_series(self):
        x = np.array([1.0, 3.0, 2.0])
        listed = pe.OrdinalPatterns(order=2, weights=lambda x, order, delay: [3, 1])
        np.testing.assert_array_equal(pe.compute_statistic(x, listed).probabilities, [0.75, 0.25])

        def mutate(series, order, delay):
            series[0] = 100
            return np.ones(2)

        with self.assertRaisesRegex(ValueError, "read-only"):
            pe.OrdinalPatterns(order=2, weights=mutate).encode(x)
        np.testing.assert_array_equal(x, [1, 3, 2])

    def test_weights_that_view_the_series_leave_it_writeable(self):
        x = np.array([1.0, 3.0, 2.0])
        patterns = pe.OrdinalPatterns(order=2, weights=lambda series, order, delay: series[:2])
        np.testing.assert_array_equal(patterns.encode(x).weights, [1, 3])
        self.assertTrue(x.flags.writeable)

    def test_no_weight_at_all(self):
        patterns = pe.OrdinalPatterns(weights=lambda x, order, delay: np.zeros(len(x) - 2))
        self.assertEqual(pe.compute_statistic([1, 3, 2, 5], patterns).status, "zero_weight")

    def test_reject_what_is_not_one_weight_for_each_window(self):
        # each case has 3 windows
        cases = {
            "one short": np.ones(2),
            "one too many": np.ones(4),
            "two dimensions": np.ones((3, 1)),
            "negative": np.array([-1.0, 1, 1]),
            "infinite": np.array([np.inf, 1, 1]),
            "nan": np.array([np.nan, 1, 1]),
        }
        for name, weights in cases.items():
            patterns = pe.OrdinalPatterns(order=2, weights=lambda x, order, delay, weights=weights: weights)
            with self.subTest(name=name):
                self.assertRaisesRegex(ValueError, "weights must", pe.compute_statistic, [1, 3, 2, 5], patterns)
                self.assertRaisesRegex(ValueError, "weights must", patterns.encode, [1, 3, 2, 5])

    def test_weights_is_a_function(self):
        for weights in (1, [1, 2], pe.VarianceWeights):
            with self.subTest(weights=weights), self.assertRaisesRegex(TypeError, "weights"):
                pe.OrdinalPatterns(weights=weights)


if __name__ == "__main__":
    unittest.main()
