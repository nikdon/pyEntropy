# pyentrp: entropy measures for time series in Python

[![PyPI](https://img.shields.io/pypi/v/pyentrp)](https://pypi.org/project/pyentrp/)
[![Python](https://img.shields.io/pypi/pyversions/pyentrp)](https://pypi.org/project/pyentrp/)
[![CI](https://github.com/nikdon/pyEntropy/actions/workflows/python-package.yml/badge.svg?branch=master)](https://github.com/nikdon/pyEntropy/actions/workflows/python-package.yml)
[![PyPI downloads](https://img.shields.io/pypi/dm/pyentrp)](https://pypistats.org/packages/pyentrp)
[![Docs](https://github.com/nikdon/pyEntropy/actions/workflows/docs.yml/badge.svg?branch=master)](https://nikdon.github.io/pyEntropy/)
[![License](https://img.shields.io/github/license/nikdon/pyEntropy)](https://github.com/nikdon/pyEntropy/blob/master/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17727789.svg)](https://doi.org/10.5281/zenodo.17727789)

**pyEntropy** (PyPI and import name: `pyentrp`) is a Python package of twenty entropy and complexity measures for time
series. Most measures quantify how regular or irregular a series is. They include **sample**, **approximate**,
**fuzzy**, **permutation**, **dispersion** and **spectral** entropy. Four multiscale functions apply these measures, or
your own, at several time scales. Typical applications are EEG, ECG and heart-rate variability, vibration and condition monitoring,
and finance.

**[Read the documentation](https://nikdon.github.io/pyEntropy/)**

- **Verified.** The results agree with EntropyHub, NeuroKit2, antropy, ordpy and PyWavelets within 1e-12 wherever the
  definitions match. The documentation [lists the differences in
  definition](https://nikdon.github.io/pyEntropy/reference/agreement.html).
- **Fast.** Vectorized NumPy code computes most measures. On long series, sample entropy sorts the templates and skips
  pairs that are too far apart to match ([timings](https://nikdon.github.io/pyEntropy/reference/performance.html)).
- **Small.** NumPy is the only runtime dependency.
- **Composable.** A measure is a statistic of a series and a functional of its value. Replace either part with your own.
- **Traceable.** A multiscale function can return the value of the statistic and the number of samples behind each
  result.
- **Typed.** Type checkers report misspelled and mistyped parameters before the code runs.

## Install

```bash
pip install pyentrp
```

pyentrp requires Python 3.11 or later and NumPy 1.26 or later. Python 3.14 requires NumPy 2.3.2 or later, and Python
3.15 requires NumPy 2.5.2 or later.
Upgrading from 2.x? `from pyentrp import entropy` still works and is deprecated. See the
[migration guide](https://nikdon.github.io/pyEntropy/how-to/migrate-from-2.html).

## Quick start

```python
import numpy as np
import pyentrp as pe

rng = np.random.default_rng(42)
t = np.arange(1000)
noise = rng.standard_normal(1000)
sine = np.sin(2 * np.pi * t / 50)

for name, x in [("white noise", noise), ("sine wave", sine)]:
    sampen = pe.sample_entropy(x, m=2)  # tolerance: 0.2 * np.std(x)
    permen = pe.permutation_entropy(x, order=3, normalize=True)
    print(f"{name:12s} SampEn={sampen:.3f}  PermEn={permen:.3f}")
```

```text
white noise  SampEn=2.202  PermEn=0.998
sine wave    SampEn=0.248  PermEn=0.491
```

A lower value indicates a more regular signal. Every measure takes the series first and all other parameters by keyword.

## Composition

A named function is the shortcut for one series. A **measure** has two parts that you can choose yourself:

```text
series --statistic--> value --functional--> number        measure = pe.Measure(statistic, functional)
```

A **statistic** is a function of a series, such as the distribution of its ordinal patterns. A **functional** turns the
value of the statistic into a number. A dict of functionals gives several results from one value, and
`functools.partial` sets their options. The examples use `noise` from the quick start.

```python
from functools import partial

ordinal = pe.OrdinalPatterns(order=4)
features = pe.Measure(ordinal, {"H": partial(pe.shannon, normalize=True), "C": pe.jensen_shannon_complexity})
print({name: round(value, 3) for name, value in features(noise).items()})
```

```text
{'H': 0.997, 'C': 0.004}
```

A multiscale function takes a measure with `measure=`, or any function of a series that returns a number with `func=`:

```python
sampen = pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate)
print(pe.multiscale(noise, measure=sampen, scales=range(1, 6)).round(3))
print(pe.multiscale(noise, func=np.std, scales=range(1, 6)).round(3))
```

```text
[2.202 1.965 1.602 1.655 1.502]
[0.989 0.749 0.592 0.528 0.462]
```

The statistic can be your own function too. Refined composite analysis combines the values of the statistic on several
coarse-grained series, and `pool=` says how:

```python
def turning_points(x):
    up = np.diff(x) > 0
    return np.array([np.count_nonzero(up[1:] != up[:-1]), len(up) - 1])


def share(counts):
    return counts[0] / counts[1]


turns = pe.Measure(turning_points, share)
print(pe.refined_composite_multiscale(noise, measure=turns, scales=range(1, 6), pool=sum).round(3))
```

```text
[0.66  0.669 0.638 0.671 0.688]
```

[Composition](https://nikdon.github.io/pyEntropy/explanation/composition.html) explains the model, including calibration
on the original series. [Use your own function](https://nikdon.github.io/pyEntropy/how-to/use-your-own-function.html)
has complete examples.

## Three measures to start with

| Function | What it quantifies |
|---|---|
| `sample_entropy(x)` | how often similar segments are still similar one sample later |
| `permutation_entropy(x, normalize=True)` | how evenly the rank orders of neighboring samples are distributed |
| `spectral_entropy(x, normalize=True)` | how evenly the power is distributed over the frequencies |

[Choose a measure](https://nikdon.github.io/pyEntropy/how-to/choose-a-measure.html) relates measures to research
questions.

## When to use another package

- [EntropyHub](https://www.entropyhub.xyz/) for MATLAB or Julia, entropies of images, or entropies of several series
  jointly.
- [NeuroKit2](https://neuropsychology.github.io/NeuroKit/) for a complete workflow for physiological signals.
- [ordpy](https://ordpy.readthedocs.io/) for a wide range of ordinal methods.
- [infomeasure](https://infomeasure.readthedocs.io/) for information theory between series, such as mutual information
  and transfer entropy.
- [AntroPy](https://raphaelvallat.com/antropy/) for fractal dimensions, and [nolds](https://github.com/CSchoel/nolds)
  for Lyapunov and Hurst exponents.
- [ComplexityMeasures.jl](https://juliadynamics.github.io/ComplexityMeasures.jl/stable/) in Julia, for many more
  estimators of probabilities and information measures.

A function of these Python packages that returns one number also works with `func=`.

## Documentation

- [Tutorial](https://nikdon.github.io/pyEntropy/tutorial.html): a first entropy analysis, in about 15 minutes
- How-to guides: [choose the parameters](https://nikdon.github.io/pyEntropy/how-to/choose-parameters.html),
  [handle short series and NaN](https://nikdon.github.io/pyEntropy/how-to/handle-missing-values.html),
  [build features for a model](https://nikdon.github.io/pyEntropy/how-to/build-features.html),
  [correct for few observations](https://nikdon.github.io/pyEntropy/how-to/correct-for-few-observations.html),
  [migrate from 2.x](https://nikdon.github.io/pyEntropy/how-to/migrate-from-2.html)
- [Explanation](https://nikdon.github.io/pyEntropy/explanation/index.html): what the measures quantify and how they
  relate to each other
- [Reference](https://nikdon.github.io/pyEntropy/reference/index.html): every measure with its paper, and
  every function

## Citing

If pyentrp contributes to your research, please cite it. The "Cite this repository" button on GitHub exports the entry
in [`CITATION.cff`](https://github.com/nikdon/pyEntropy/blob/master/CITATION.cff). The BibTeX entry is:

```bibtex
@software{pyentrp,
  author = {Donets, Nikolay},
  title  = {pyEntropy (pyentrp): entropy measures for time series in Python},
  doi    = {10.5281/zenodo.17727789},
  url    = {https://github.com/nikdon/pyEntropy}
}
```

Please also cite the original paper of each measure that you use. The
[reference](https://nikdon.github.io/pyEntropy/reference/index.html) links every paper.

## Acknowledgements

Raphael Vallat sped up permutation entropy and added base-2 logarithms and normalization (2018).
Samuel Dotson contributed weighted permutation entropy (2021).

## Contributing

Bug reports, fixes and new measures are welcome. Please open an [issue](https://github.com/nikdon/pyEntropy/issues) or a
pull request. In `pyentrp/`, each package answers one question, as the tree on the
[architecture page](https://nikdon.github.io/pyEntropy/explanation/architecture.html) shows.
[Contributing](https://nikdon.github.io/pyEntropy/contributing.html) describes the setup and the steps to add a
measure.

## License

Apache-2.0. See [LICENSE](https://github.com/nikdon/pyEntropy/blob/master/LICENSE).
