"""Mistakes that a type checker must report, one per line marked `# error` (see tests/test_typing.py).

This file is only read by the type checker. It would fail at run time, and unittest must not import it.
"""

import numpy as np
from numpy.typing import NDArray

import pyentrp as pe
from pyentrp.typing import Series

x = np.random.default_rng(0).standard_normal(500)
grid = [1, 2]

# wrong type
pe.sample_entropy(x, m=2.0)  # error
pe.sample_entropy(x, tolerance="0.2")  # error
pe.permutation_entropy(x, normalize="yes")  # error
pe.dispersion_entropy(x, fluctuation=1.5)  # error
pe.spectral_entropy(x, band=(1, "10"))  # error
pe.spectral_entropy(x, band=[1, 10, 20])  # error
pe.time_delay_embedding(x, m=3.0, delay=1)  # error
pe.TemplateMatching(m="2")  # error
pe.TemplateMatching(tolerance=[0.2])  # error
pe.OrdinalPatterns(order=3.0)  # error
pe.StandardDeviationTolerance(reference="local")  # error
pe.coarse_grain(x, scale=2, method="median")  # error

# misspelled option
pe.dispersion_entropy(x, mapping="normal")  # error
pe.spectral_entropy(x, method="fft")  # error
pe.DispersionPatterns(mapping="normal")  # error

# the string of a choice: it runs, but the parameter takes the enum
pe.dispersion_entropy(x, mapping="linear")  # error
pe.spectral_entropy(x, method="welch")  # error
pe.coarse_grain(x, scale=2, method="variance")  # error
pe.StandardDeviationTolerance(reference="derived")  # error
pe.WaveletEnergy(wavelet="db2")  # error
pe.DistanceHistogram(bins="rice")  # error

pe.DerivedSeries(x, kind="mean")  # error

# unknown keyword
pe.sample_entropy(x, mm=2)  # error
pe.permutation_entropy(x, dimension=3)  # error
pe.TemplateMatching(mm=2)  # error
pe.OrdinalPatterns(normalize=True)  # error

# positional parameter
pe.sample_entropy(x, 2)  # error
pe.time_delay_embedding(x, 3, 1)  # error
pe.TemplateMatching(2)  # error
pe.OrdinalPatterns(3)  # error
pe.coarse_grain(x, 2)  # error

# wrong options of a function of a statistic
counts = pe.compute_statistic(x, pe.OrdinalPatterns())
pe.shannon(counts, normalise=True)  # error
pe.renyi(counts, alpha=2)  # error
pe.renyi(counts, q="2")  # error
pe.jensen_shannon_complexity(counts, normalize=True)  # error
pe.shannon(counts, True)  # error

# a function of another statistic
pe.Measure(pe.TemplateMatching(), pe.shannon)  # error
pe.Measure(pe.OrdinalPatterns(), pe.entropy_rate)  # error
pe.Measure(pe.OrdinalPatterns(), {"H": pe.entropy_rate})  # error
pe.Measure(pe.OrdinalPatterns(), pe.additive_smoothing)  # error
pe.Measure(pe.OrdinalPatterns(), {"H": pe.additive_smoothing})  # error
pe.entropy_rate(pe.compute_statistic(x, pe.OrdinalPatterns()))  # error


# not a statistic or not a function
def count(series: Series) -> int:
    return len(series)


pe.Measure(1, float)  # error
pe.Measure(count, "shannon")  # error
pe.Measure(count, pe.shannon)  # error
pe.compute_statistic(x, pe.shannon_entropy(x))  # error
pe.OrdinalPatterns(weights=1)  # error

# procedures
single = pe.Measure(pe.OrdinalPatterns(), pe.shannon)
grouped = pe.Measure(pe.OrdinalPatterns(), {"H": pe.shannon})
pe.multiscale(x, pe.sample_entropy, grid)  # error
pe.multiscale(x, measure=pe.sample_entropy, scales=grid)  # error
pe.multiscale(x, measure=single)  # error
pe.multiscale(x, measure=single, scales=[5.0])  # error
pe.composite_multiscale(x, measure=single, scales=grid, coarse_graining="median")  # error
pe.refined_composite_multiscale(x, func=np.ptp, scales=grid)  # error
pe.refined_composite_multiscale(x, scales=grid)  # error
pe.hierarchical(x, measure=single, depth=3.0)  # error
pe.refined_composite_multiscale(x, measure=single, scales=grid, pool=1)  # error
matched = pe.Measure(pe.TemplateMatching(), pe.entropy_rate)
pe.refined_composite_multiscale(x, measure=matched, scales=grid, pool=pe.pooled_counts)  # error
pe.refined_composite_multiscale(x, measure=single, scales=grid, pool=len, diagnostics=True)  # error
single.value(pe.compute_statistic(x, pe.TemplateMatching()))  # error


def bad_widening(statistic: pe.Statistic[int]) -> pe.Statistic[int | str]:
    return statistic  # error


# the shape of a result
a: float = grouped(x)  # error
b: float = pe.multiscale(x, measure=single, scales=grid)  # error
c: NDArray[np.float64] = pe.multiscale(x, measure=grouped, scales=grid)  # error
d: NDArray[np.float64] = pe.multiscale(x, measure=single, scales=grid, diagnostics=True)  # error

# a composition takes the settings of the measure, not a series
pe.compositions.permutation_entropy(x)  # error
pe.compositions.sample_entropy(order=3)  # error
