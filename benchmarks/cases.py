"""Benchmark inputs and registered pyentrp cases.

Add a benchmark by decorating a function with `@bench("label")`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

import pyentrp as pe

if TYPE_CHECKING:
    from collections.abc import Callable


SHANNON_SYMBOL_COUNT = 10
BATCH_SERIES_COUNT = 32


@dataclass(frozen=True, eq=False)
class BenchmarkData:
    """Store generated inputs used by benchmarks for one series length.

    Attributes
    ----------
    series : np.ndarray
        White noise.
    tolerance : float
        0.2 standard deviations of `series`.
    symbols : np.ndarray
        Quantile-bin indices of `series`, from 0 to SHANNON_SYMBOL_COUNT - 1.
    batch : np.ndarray
        BATCH_SERIES_COUNT further series of white noise, one per row.

    """

    series: np.ndarray
    tolerance: float
    symbols: np.ndarray
    batch: np.ndarray


def make_data(n: int, seed: int = 0) -> BenchmarkData:
    """Generate white noise and derived inputs for a series of length `n`."""
    series = np.random.default_rng(seed).standard_normal(n)
    quantile_levels = np.arange(1, SHANNON_SYMBOL_COUNT) / SHANNON_SYMBOL_COUNT
    bin_edges = np.quantile(series, quantile_levels)
    return BenchmarkData(
        series=series,
        tolerance=0.2 * float(np.std(series)),
        symbols=np.digitize(series, bin_edges),
        batch=np.random.default_rng(seed + 1).standard_normal((BATCH_SERIES_COUNT, n)),
    )


@dataclass(frozen=True)
class Case:
    """Describe a benchmark and the computation it runs."""

    label: str
    run: Callable[[BenchmarkData], object]


CASES: list[Case] = []


def bench(label: str):
    """Register a benchmark whose function receives `BenchmarkData` and runs the computation."""
    if any(c.label == label for c in CASES):
        raise ValueError(f"bench({label!r}): label already used")

    def register(fn: Callable[[BenchmarkData], object]) -> Callable[[BenchmarkData], object]:
        CASES.append(Case(label, fn))
        return fn

    return register


@bench(f"shannon_entropy ({SHANNON_SYMBOL_COUNT} quantile bins)")
def _benchmark_shannon_entropy(data: BenchmarkData):
    return pe.shannon_entropy(data.symbols)


@bench("permutation_entropy (order 3)")
def _benchmark_permutation_entropy_order_3(data: BenchmarkData):
    return pe.permutation_entropy(data.series, order=3)


@bench("permutation_entropy (order 6)")
def _benchmark_permutation_entropy_order_6(data: BenchmarkData):
    return pe.permutation_entropy(data.series, order=6)


@bench("weighted_permutation_entropy (order 3)")
def _benchmark_weighted_permutation_entropy_order_3(data: BenchmarkData):
    return pe.weighted_permutation_entropy(data.series, order=3)


@bench("multiscale permutation_entropy (order 3, scale 5)")
def _benchmark_multiscale_permutation_entropy(data: BenchmarkData):
    return pe.multiscale(data.series, measure=pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon), scales=range(1, 6))


@bench("dispersion_entropy (6 classes, m 3)")
def _benchmark_dispersion_entropy(data: BenchmarkData):
    return pe.dispersion_entropy(data.series, classes=6, m=3)


@bench("composite_multiscale permutation_entropy (order 3, scale 5)")
def _benchmark_composite_multiscale_permutation(data: BenchmarkData):
    return pe.composite_multiscale(
        data.series, measure=pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon), scales=range(1, 6)
    )


@bench("refined_composite_multiscale dispersion_entropy (6 classes, m 3, scale 5)")
def _benchmark_refined_composite_multiscale_dispersion(data: BenchmarkData):
    return pe.refined_composite_multiscale(
        data.series, measure=pe.Measure(pe.DispersionPatterns(classes=6, m=3), pe.shannon), scales=range(1, 6)
    )


@bench("sample_entropy (m=2)")
def _benchmark_sample_entropy(data: BenchmarkData):
    return pe.sample_entropy(data.series, m=2, tolerance=data.tolerance)


@bench("multiscale sample_entropy (m=2, scale 5)")
def _benchmark_multiscale_entropy(data: BenchmarkData):
    return pe.multiscale(
        data.series,
        measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=data.tolerance), pe.entropy_rate),
        scales=range(1, 6),
    )


@bench("composite_multiscale sample_entropy (m=2, scale 5)")
def _benchmark_composite_multiscale_entropy(data: BenchmarkData):
    return pe.composite_multiscale(
        data.series,
        measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=data.tolerance), pe.entropy_rate),
        scales=range(1, 6),
    )


@bench("refined_composite_multiscale sample_entropy (m=2, scale 5)")
def _benchmark_rcmse(data: BenchmarkData):
    return pe.refined_composite_multiscale(
        data.series,
        measure=pe.Measure(pe.TemplateMatching(m=2, tolerance=data.tolerance), pe.entropy_rate),
        scales=range(1, 6),
    )


@bench("fuzzy_entropy (m=2)")
def _benchmark_fuzzy_entropy(data: BenchmarkData):
    return pe.fuzzy_entropy(data.series, m=2, tolerance=data.tolerance, exponent=2)


@bench("approximate_entropy (m=2)")
def _benchmark_approximate_entropy(data: BenchmarkData):
    return pe.approximate_entropy(data.series, m=2, tolerance=data.tolerance)


@bench("range_entropy (m=2, r=0.2)")
def _benchmark_range_entropy(data: BenchmarkData):
    return pe.range_entropy(data.series, m=2, tolerance=0.2)


@bench("cosine_similarity_entropy (m=2)")
def _benchmark_cosine_similarity_entropy(data: BenchmarkData):
    return pe.cosine_similarity_entropy(data.series, m=2)


@bench("distribution_entropy (m=2, 512 bins)")
def _benchmark_distribution_entropy(data: BenchmarkData):
    return pe.distribution_entropy(data.series, m=2)


@bench("bubble_entropy (m=10)")
def _benchmark_bubble_entropy(data: BenchmarkData):
    return pe.bubble_entropy(data.series, m=10)


@bench("amplitude_aware_permutation_entropy (order 3)")
def _benchmark_amplitude_aware_permutation_entropy(data: BenchmarkData):
    return pe.amplitude_aware_permutation_entropy(data.series, order=3)


@bench("statistical_complexity (order 4)")
def _benchmark_statistical_complexity(data: BenchmarkData):
    return pe.statistical_complexity(data.series, order=4)


@bench("reverse_dispersion_entropy (6 classes, m 3)")
def _benchmark_reverse_dispersion_entropy(data: BenchmarkData):
    return pe.reverse_dispersion_entropy(data.series, classes=6, m=3)


@bench("slope_entropy (m=3)")
def _benchmark_slope_entropy(data: BenchmarkData):
    return pe.slope_entropy(data.series, m=3)


@bench("lempel_ziv_complexity (median)")
def _benchmark_lempel_ziv_complexity(data: BenchmarkData):
    return pe.lempel_ziv_complexity(data.series)


@bench("corrected_conditional_entropy (6 levels)")
def _benchmark_corrected_conditional_entropy(data: BenchmarkData):
    return pe.corrected_conditional_entropy(data.series)


@bench("spectral_entropy (welch)")
def _benchmark_spectral_entropy(data: BenchmarkData):
    return pe.spectral_entropy(data.series, method=pe.SpectrumMethod.WELCH)


@bench("svd_entropy (m 3)")
def _benchmark_svd_entropy(data: BenchmarkData):
    return pe.svd_entropy(data.series, m=3)


@bench("wavelet_entropy (db4)")
def _benchmark_wavelet_entropy(data: BenchmarkData):
    return pe.wavelet_entropy(data.series)


# One ordinal statistic with four functions, and the same four numbers from four measures


@bench("4 functions of one ordinal statistic (order 4)")
def _benchmark_functions_of_one_statistic(data: BenchmarkData):
    functions = {
        "shannon": pe.shannon,
        "renyi": pe.renyi,
        "tsallis": pe.tsallis,
        "complexity": pe.jensen_shannon_complexity,
    }
    return pe.Measure(pe.OrdinalPatterns(order=4), functions)(data.series)


@bench("4 separate ordinal measures (order 4)")
def _benchmark_separate_measures(data: BenchmarkData):
    functions = (pe.shannon, pe.renyi, pe.tsallis, pe.jensen_shannon_complexity)
    return [pe.Measure(pe.OrdinalPatterns(order=4), function)(data.series) for function in functions]


# A named function and the composition that defines it; the named functions are timed above


@bench("composed permutation_entropy (order 3)")
def _benchmark_composed_permutation_entropy(data: BenchmarkData):
    return pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon)(data.series)


@bench("composed sample_entropy (m=2)")
def _benchmark_composed_sample_entropy(data: BenchmarkData):
    return pe.Measure(pe.TemplateMatching(m=2, tolerance=data.tolerance), pe.entropy_rate)(data.series)


# Pooling defined by the caller


def _direction_counts(series: np.ndarray) -> np.ndarray:
    """Count the steps that do not rise and the steps that rise."""
    return np.bincount(np.diff(series) > 0, minlength=2)


def _bits(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)))


@bench("refined_composite_multiscale user statistic, pool=sum (scale 8)")
def _benchmark_user_pooling(data: BenchmarkData):
    measure = pe.Measure(_direction_counts, _bits)
    return pe.refined_composite_multiscale(data.series, measure=measure, pool=sum, scales=[8])


@bench("refined_composite_multiscale permutation_entropy, pool=pooled_counts (order 3, scale 5)")
def _benchmark_pooled_counts(data: BenchmarkData):
    measure = pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon)
    return pe.refined_composite_multiscale(data.series, measure=measure, pool=pe.pooled_counts, scales=range(1, 6))


@bench("permutation_entropy (order 9)")
def _benchmark_permutation_entropy_order_9(data: BenchmarkData):
    return pe.permutation_entropy(data.series, order=9)


@bench(f"permutation_entropy, batch of {BATCH_SERIES_COUNT} series (order 3)")
def _benchmark_permutation_entropy_batch(data: BenchmarkData):
    return pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon)(data.batch, axis=-1)


@bench("composite_multiscale permutation_entropy, diagnostics (order 3, scale 5)")
def _benchmark_composite_diagnostics(data: BenchmarkData):
    measure = pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon)
    return pe.composite_multiscale(data.series, measure=measure, scales=range(1, 6), diagnostics=True).values
