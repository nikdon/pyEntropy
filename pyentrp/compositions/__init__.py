"""Established measures as `Measure` objects, for multiscale procedures and several results.

Each function takes the settings of a measure and returns a `Measure`: a statistic and a functional of its value. The
function has the name of the measure in the literature.

Which to use:

- One number from one series: a named function, such as `pyentrp.sample_entropy`.
- Several time scales or several results: a function of this package.
- A measure without a named function, such as Rényi permutation entropy: a function of this package.
- Your own parts: `Measure`.

A multiscale procedure computes a default tolerance and the limits of the dispersion classes from the original series.
A named function passed as ``func=`` computes them again from each derived series.

`pyentrp.refined_composite_multiscale` also needs ``pool=`` for approximate, distribution, spectral and SVD entropy and
for the three wavelet entropies, because their statistics have no usual way to be pooled.

Examples
--------
>>> from pyentrp import compositions, multiscale
>>> x = [4, 7, 9, 10, 6, 11, 3, 8, 5, 12]
>>> measure = compositions.permutation_entropy(order=2)
>>> round(measure(x), 3)
0.918
>>> multiscale(x, measure=measure, scales=[1, 2]).round(3)
array([0.918, 1.   ])

"""

from .frequencies import renyi_wavelet_entropy, spectral_entropy, svd_entropy, tsallis_wavelet_entropy, wavelet_entropy
from .ordinal_patterns import (
    amplitude_aware_permutation_entropy,
    complexity_entropy_causality_plane,
    permutation_entropy,
    renyi_permutation_entropy,
    statistical_complexity,
    tsallis_permutation_entropy,
    weighted_permutation_entropy,
)
from .symbols import dispersion_entropy, reverse_dispersion_entropy, slope_entropy
from .template_matching import approximate_entropy, distribution_entropy, fuzzy_entropy, sample_entropy

__all__ = [
    "amplitude_aware_permutation_entropy",
    "approximate_entropy",
    "complexity_entropy_causality_plane",
    "dispersion_entropy",
    "distribution_entropy",
    "fuzzy_entropy",
    "permutation_entropy",
    "renyi_permutation_entropy",
    "renyi_wavelet_entropy",
    "reverse_dispersion_entropy",
    "sample_entropy",
    "slope_entropy",
    "spectral_entropy",
    "statistical_complexity",
    "svd_entropy",
    "tsallis_permutation_entropy",
    "tsallis_wavelet_entropy",
    "wavelet_entropy",
    "weighted_permutation_entropy",
]
