"""Rounding on flat or quantized data must not create structure, and repeats must not make a search slow."""

import math
import unittest
from unittest import mock

import numpy as np

import pyentrp as pe
from pyentrp.measures import conditional

SCALED = (pe.multiscale, pe.composite_multiscale, pe.refined_composite_multiscale)
PATTERN_MEASURES = (pe.Measure(pe.OrdinalPatterns(), pe.shannon), pe.Measure(pe.DispersionPatterns(), pe.shannon))


class TestVarianceOfFlatBlocks(unittest.TestCase):
    def test_constant_blocks_have_zero_variance(self):
        """Give 0 when every block is constant, although the mean of 0.1, 0.1, 0.1 is rounded."""
        x = np.tile([0.1] * 3 + [0.7] * 3, 50)
        for measure in PATTERN_MEASURES:
            with self.subTest(measure=measure):
                self.assertEqual(
                    pe.multiscale(x, measure=measure, scales=range(1, 4), coarse_graining="variance")[2], 0.0
                )

    def test_constant_series(self):
        for method in SCALED:
            for measure in PATTERN_MEASURES:
                with self.subTest(method=method.__name__, measure=measure):
                    result = method(np.full(200, 0.1), measure=measure, scales=range(1, 8), coarse_graining="variance")
                    np.testing.assert_array_equal(result[1:], np.zeros(6))

    def test_unsigned_integers_do_not_wrap(self):
        x = np.random.default_rng(0).integers(0, 256, 300).astype(np.uint8)
        np.testing.assert_array_equal(
            pe.multiscale(
                x, measure=pe.Measure(pe.OrdinalPatterns(), pe.shannon), scales=range(1, 5), coarse_graining="variance"
            ),
            pe.multiscale(
                x.astype(float),
                measure=pe.Measure(pe.OrdinalPatterns(), pe.shannon),
                scales=range(1, 5),
                coarse_graining="variance",
            ),
        )

    def test_integer_offsets_keep_variance_and_template_distances(self):
        x = np.array([0, 1, 0, 2, 0, 1, 0, 2])
        expected = pe.sample_entropy(x, m=0, tolerance=0.5)
        for offset, dtype in ((2**62, np.int64), (-(2**62), np.int64), (2**63, np.uint64)):
            with self.subTest(offset=offset):
                recorded = x.astype(dtype) + dtype(offset)
                np.testing.assert_array_equal(pe.coarse_grain(recorded, scale=2, method="variance"), [0.5, 2, 0.5, 2])
                np.testing.assert_array_equal(
                    pe.multiscale(recorded, scales=[2], coarse_graining="variance", func=np.max), [2]
                )
                self.assertEqual(pe.sample_entropy(recorded, m=0, tolerance=0.5), expected)
                self.assertEqual(pe.sample_entropy(recorded, m=0), pe.sample_entropy(x, m=0))


class TestCosineThreshold(unittest.TestCase):
    def test_angles_equal_to_the_tolerance_match(self):
        """Include pairs at exactly 45, 60, 90, 120 and 135 degrees, checked in integer arithmetic."""
        rng = np.random.default_rng(2)
        # tolerance -> (sign of the cosine, 4 * cosine ** 2)
        for tolerance, (sign, square) in {
            0.25: (1, 2),
            1 / 3: (1, 1),
            0.5: (0, 0),
            2 / 3: (-1, 1),
            0.75: (-1, 2),
        }.items():
            for m in (2, 3, 4):
                x = rng.integers(-1, 2, 60)
                windows = [[int(v) for v in x[i : i + m]] for i in range(len(x) - m + 1)]
                similar = total = 0
                for i, u in enumerate(windows):
                    for v in windows[i + 1 :]:
                        total += 1
                        uu, vv = sum(a * a for a in u), sum(b * b for b in v)
                        dot = sum(a * b for a, b in zip(u, v, strict=True))
                        # signed squares keep the order of the cosines
                        similar += uu * vv > 0 and 4 * dot * abs(dot) >= sign * square * uu * vv
                b = similar / total
                expected = -(b * math.log2(b) + (1 - b) * math.log2(1 - b))
                with self.subTest(tolerance=tolerance, m=m):
                    self.assertAlmostEqual(
                        pe.cosine_similarity_entropy(x, m=m, tolerance=tolerance), expected, places=12
                    )

    def test_opposite_templates_never_match(self):
        """Exclude an angle of 180 degrees for every tolerance below 1, although the cosine rounds to -1."""
        rng = np.random.default_rng(3)
        for m in (1, 2, 3, 8):
            u = rng.standard_normal(m)
            # non-overlapping templates u and -u, of different lengths
            rows = np.array([u, -3 * u, 0.7 * u, -u, -0.1 * u])
            x = rows.T.ravel()
            b = 4 / 10  # pairs with the same direction
            expected = -(b * math.log2(b) + (1 - b) * math.log2(1 - b))
            for tolerance in (1e-12, 0.5, 0.999, 1 - 1e-8, 1 - 1e-9, math.nextafter(1.0, 0.0)):
                with self.subTest(m=m, tolerance=tolerance):
                    result = pe.cosine_similarity_entropy(x, m=m, tolerance=tolerance, delay=len(rows))
                    self.assertAlmostEqual(result, expected, places=12)

    def test_cosine_threshold_near_parallel_and_antiparallel(self):
        # The closer pair has an angle of atan(1e-8) from parallel or antiparallel.
        angle = math.atan(1e-8) / math.pi
        self.assertGreater(angle, 1e-10)
        self.assertEqual(pe.cosine_similarity_entropy([1, 0, 1, 1e-8], tolerance=1e-10), 0.0)
        self.assertEqual(pe.cosine_similarity_entropy([1, 0, -1, 1e-8], tolerance=1 - 1e-10), 0.0)


class TestDistributionOfEqualDistances(unittest.TestCase):
    def test_distinct_distances_do_not_depend_on_the_bin_count(self):
        """Keep distances apart that differ by more than rounding, even if the bins are finer than the floats."""
        for gap in (2**-40, 2**-44, 2**-48):
            for bins in (2, 64, 128, 512, 100_000):
                with self.subTest(gap=gap, bins=bins):
                    # the distances are 1 - gap, 1 - gap and 1
                    result = pe.distribution_entropy([0, gap, 1, 1], bins=bins, normalize=False)
                    self.assertAlmostEqual(result, math.log2(3) - 2 / 3, places=12)

    def test_large_offsets_keep_distinct_distances(self):
        """Keep representably distinct distances after adding an offset."""
        x = np.array([0, 0.125, 1, 1])
        expected = math.log2(3) - 2 / 3
        for offset in (0, 1000, 1e15, -1e15):
            for bins in (2, 512):
                with self.subTest(offset=offset, bins=bins):
                    self.assertAlmostEqual(pe.distribution_entropy(x + offset, bins=bins, normalize=False), expected)

    def test_distances_equal_up_to_rounding(self):
        """Give 0 instead of failing to split a range of one rounding error into bins."""
        x = [0.3, 0.1 + 0.2, 0.9, 0.9]
        self.assertNotEqual(x[0], x[1])
        for bins in (2, 512, "sturges"):
            with self.subTest(bins=bins):
                self.assertEqual(pe.distribution_entropy(x, bins=bins), 0.0)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(pe.multiscale(x, func=pe.distribution_entropy, scales=range(1, 3))[0], 0.0)


def _exhaustive_cce(x, levels, limit):
    """Evaluate every length, up to the first at which all patterns are unique if there is no limit."""
    z = conditional.quantize(np.asarray(x, dtype=float), levels).tolist()
    curve, previous = [], 0.0
    for length in range(1, (limit or len(z)) + 1):
        windows = [tuple(z[i : i + length]) for i in range(len(z) - length + 1)]
        counts = np.array(list({w: windows.count(w) for w in windows}.values()))
        p = counts / len(windows)
        entropy = float(-np.sum(p * np.log(p)))
        single = np.sum(counts == 1) / len(windows) if length > 1 else 0.0
        first = curve[0] if curve else 0.0
        curve.append(entropy - previous + single * first)
        previous = entropy
        if limit is None and len(counts) == len(windows):
            break
    return max(min(curve), 0.0)


class TestConditionalEntropySearch(unittest.TestCase):
    def test_skipping_lengths_keeps_the_exact_minimum(self):
        rng = np.random.default_rng(4)
        for n in (12, 40, 70):
            noise = rng.standard_normal(n)
            flat, repeated = noise.copy(), noise.copy()
            flat[n // 4 : 3 * n // 4] = 0.0
            repeated[n // 3 : 2 * (n // 3)] = noise[: n // 3]
            for name, x in (("noise", noise), ("flat", flat), ("repeated", repeated), ("walk", np.cumsum(noise))):
                for levels in (2, 6):
                    for limit in (None, 5, n // 2, n):
                        with self.subTest(n=n, x=name, levels=levels, limit=limit):
                            result = pe.corrected_conditional_entropy(x, levels=levels, max_length=limit)
                            self.assertAlmostEqual(result, _exhaustive_cce(x, levels, limit), places=11)

    def test_long_repeats_need_few_evaluations(self):
        """Do not evaluate every length up to that of the longest repeated stretch."""
        noise = np.random.default_rng(0).standard_normal(6000)
        flat, repeated = noise.copy(), noise.copy()
        flat[1500:4500] = 0.0
        repeated[2000:4000] = noise[:2000]
        for name, x in (("flat", flat), ("repeated", repeated)):
            with self.subTest(x=name), mock.patch.object(conditional.np, "unique", wraps=np.unique) as unique:
                pe.corrected_conditional_entropy(x)
                self.assertLess(unique.call_count, 300)


if __name__ == "__main__":
    unittest.main()
