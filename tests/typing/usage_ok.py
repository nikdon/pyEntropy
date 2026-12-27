"""Valid calls of the public API. A type checker must report nothing for this file (see tests/test_typing.py)."""

import operator
from dataclasses import dataclass
from functools import partial
from typing import assert_type

import numpy as np
from numpy.typing import NDArray

import pyentrp as pe
from pyentrp.typing import Series

x = np.random.default_rng(0).standard_normal(500)
y = [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 3.0]
grid = [1, 2, 4, np.int64(5)]

# named measures take the series first and the rest as keywords
a: float = pe.sample_entropy(x)
b: float = pe.sample_entropy(y, m=1, tolerance=0.5)
c: float = pe.sample_entropy(x, m=2, tolerance=0.2 * np.std(x))
d: float = pe.dispersion_entropy(x, classes=6, m=2, mapping=pe.DispersionMapping.LINEAR, fluctuation=True)
e: float = pe.fuzzy_entropy(x, m=2, tolerance=0.2 * np.std(x), exponent=2)
f: float = pe.approximate_entropy(x, m=2)
g: float = pe.range_entropy(x, m=2, tolerance=0.2, method=pe.RangeMethod.APPROXIMATE)
h: float = pe.distribution_entropy(x, m=2, bins=pe.BinRule.STURGES)
i: float = pe.bubble_entropy(x, m=10)
j: float = pe.spectral_entropy(x, fs=100, method=pe.SpectrumMethod.WELCH, nperseg=128, band=(1, 10))
k: float = pe.shannon_entropy("1112345")

# NumPy integers and floats stand for int and float
m: float = pe.sample_entropy(x, m=np.int64(2), tolerance=np.float32(0.1))
n: float = pe.permutation_entropy(x, order=np.int64(3), delay=np.int8(1))
o: float = pe.spectral_entropy(x, fs=np.float64(100), method=pe.SpectrumMethod.WELCH, nperseg=np.int32(128))

# the statistic of a statistic, and functions of it
distribution = pe.compute_statistic(x, pe.OrdinalPatterns(order=4, delay=2))
assert_type(distribution, pe.Distribution)
p: float = pe.renyi(distribution, q=2, normalize=True)
q: float = pe.tsallis(distribution, q=np.float32(1.5))
r: float = pe.shannon(pe.additive_smoothing(distribution, pseudocount=0.5), normalize=True)
s: float = pe.miller_madow(pe.Distribution.from_counts([3, 1]))
weighted = pe.OrdinalPatterns(weights=pe.VarianceWeights())
aware = pe.OrdinalPatterns(weights=pe.AmplitudeWeights(amplitude=np.float32(0.25)))

# a measure carries the statistic's value type and the result type
single = pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon)
assert_type(single, pe.Measure[pe.Distribution, float])
configured = pe.Measure(pe.OrdinalPatterns(), partial(pe.renyi, q=2))
assert_type(configured, pe.Measure[pe.Distribution, float])


def corrected(counts: pe.Distribution) -> float:
    return pe.shannon(pe.additive_smoothing(counts))


estimated = pe.Measure(weighted, corrected)
assert_type(estimated, pe.Measure[pe.Distribution, float])
matched = pe.Measure(pe.TemplateMatching(m=2, tolerance=pe.StandardDeviationTolerance(0.2)), pe.entropy_rate)
assert_type(matched, pe.Measure[pe.TemplateMatches, float])
fuzzy = pe.Measure(pe.FuzzyTemplateMatching(exponent=np.float32(2)), pe.entropy_rate)
approximate = pe.Measure(pe.TemplatewiseMatching(tolerance=0.2), pe.entropy_rate)
grouped = pe.Measure(pe.OrdinalPatterns(order=3), {"H": pe.shannon, "C": pe.jensen_shannon_complexity})
assert_type(grouped, pe.Measure[pe.Distribution, dict[str, float]])

assert_type(single(x), float)
assert_type(grouped(x), dict[str, float])
assert_type(single.value(distribution), float)
assert_type(grouped.value(distribution), dict[str, float])
batch: NDArray[np.float64] = single(x.reshape(5, 100), axis=-1)
columns: dict[str, NDArray[np.float64]] = grouped(x.reshape(5, 100), axis=1)

# the shape of a result follows the measure
mse: NDArray[np.float64] = pe.multiscale(x, measure=matched, scales=grid)
cmse: NDArray[np.float64] = pe.composite_multiscale(x, measure=fuzzy, scales=grid)
rcmse: NDArray[np.float64] = pe.refined_composite_multiscale(x, measure=matched, scales=grid)
totals: NDArray[np.float64] = pe.refined_composite_multiscale(x, measure=single, scales=grid, pool=pe.pooled_counts)
variance: NDArray[np.float64] = pe.multiscale(
    x, measure=single, scales=grid, coarse_graining=pe.CoarseGraining.VARIANCE
)
tree: NDArray[np.float64] = pe.hierarchical(x, measure=approximate, depth=3)
features: dict[str, NDArray[np.float64]] = pe.multiscale(x, measure=grouped, scales=grid)
composite_features: dict[str, NDArray[np.float64]] = pe.composite_multiscale(x, measure=grouped, scales=grid)
refined_features: dict[str, NDArray[np.float64]] = pe.refined_composite_multiscale(x, measure=grouped, scales=grid)
tree_features: dict[str, NDArray[np.float64]] = pe.hierarchical(x, measure=grouped)
result: pe.MultiscaleResult = pe.multiscale(x, measure=matched, scales=grid, diagnostics=True)
pooled_profile: pe.MultiscaleResult = pe.refined_composite_multiscale(x, measure=grouped, scales=grid, diagnostics=True)
tree_profile: pe.MultiscaleResult = pe.hierarchical(x, measure=single, diagnostics=True)


# any function of a series works, typed or not
def spread(series: Series) -> float:
    return float(np.ptp(series))


custom: NDArray[np.float64] = pe.multiscale(x, func=spread, scales=grid)
anonymous: NDArray[np.float64] = pe.hierarchical(x, func=lambda series: float(np.max(series)), depth=2)


# a statistic is a function of a series, or an object with a fit method
def positive(series: Series) -> pe.Distribution:
    return pe.Distribution.from_counts(np.bincount((np.asarray(series) > 0).astype(np.intp), minlength=2))


assert_type(pe.Measure(positive, pe.shannon), pe.Measure[pe.Distribution, float])
assert_type(pe.compute_statistic(x, positive), pe.Distribution)


@dataclass(frozen=True)
class AboveMean:
    def __call__(self, series: Series) -> str:
        return str(len(series))

    def fit(self, original: Series) -> pe.FittedStatistic[int]:
        threshold = float(np.mean(original))
        return pe.FittedStatistic(
            lambda derived: operator.index(np.count_nonzero(derived.series > threshold)), pool=sum
        )


assert_type(pe.compute_statistic(x, AboveMean()), int)
adaptive = pe.Measure(AboveMean(), float)
assert_type(adaptive, pe.Measure[int, float])

# utilities
coarse: NDArray[np.float64] = pe.coarse_grain(x, scale=2, method=pe.CoarseGraining.VARIANCE)
shifted: NDArray[np.float64] = pe.coarse_grain(x, scale=2, method=pe.CoarseGraining.TIME_SHIFT)
from_array: NDArray[np.float64] = pe.multiscale(x, func=np.std, scales=np.arange(1, 4))
from_range: NDArray[np.float64] = pe.composite_multiscale(x, func=np.std, scales=range(1, 4))
embedded: NDArray[np.float64] = pe.time_delay_embedding(x, m=3, delay=np.int64(2)).copy()

relative = pe.sample_entropy([1.0, 2.0, 3.0, 4.0], tolerance=pe.StandardDeviationTolerance(0.1))

# a composition carries the same types as the measure it stands for
assert_type(pe.compositions.permutation_entropy(order=4), pe.Measure[pe.Distribution, float])
assert_type(pe.compositions.sample_entropy(m=1), pe.Measure[pe.TemplateMatches, float])
assert_type(pe.compositions.complexity_entropy_causality_plane(), pe.Measure[pe.Distribution, dict[str, float]])
