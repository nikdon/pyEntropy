# Change Log

## 3.0.0 (unreleased)

### Breaking changes

- Remove support for Python 3.10. pyentrp requires Python 3.11 or later.
- The new API is in the `pyentrp` package: `import pyentrp as pe`. Its functions take all parameters except the series
  by keyword, and some names, defaults and results differ from 2.x. `from pyentrp import entropy` keeps the 2.x API.

### Deprecated

- The module `pyentrp.entropy`. It keeps the names, signatures, defaults and results of 2.3.0, and every function
  issues a `DeprecationWarning` that names its replacement. The
  [migration guide](docs/how-to/migrate-from-2.md) lists the few differences, mostly for degenerate input.

### Features

- New measures: approximate, range, cosine similarity, distribution, amplitude-aware permutation, bubble, reverse
  dispersion, slope, corrected conditional, spectral, SVD and wavelet entropy, statistical complexity and Lempel-Ziv
  complexity.
- Compose measures from a statistic of the series and a functional of it: `pe.Measure(statistic, functional)`, or a
  dict of named functionals for several results from one statistic. `pe.compute_statistic` returns only the statistic.
- Use your own function of a series as a statistic. A class with a `fit` method calibrates on the original series, and
  `pool=` of `refined_composite_multiscale` says how to combine statistics.
- Weight ordinal patterns by variance, by amplitude or with your own function.
- Evaluate distributions with Shannon, Rényi and Tsallis entropy, statistical complexity and disequilibrium.
- Correct estimates from few observations with `additive_smoothing`, `james_stein`, `miller_madow` and `chao_shen`.
- Apply any measure or function at several scales with `multiscale`, `composite_multiscale`,
  `refined_composite_multiscale` and `hierarchical`, on any list of scales and on batches of series.
- Inspect the statistic, status and number of samples behind each value with `diagnostics=True`.
- Coarse-grain by the mean or the variance.
- Time-shift multiscale entropy (Pham, 2017) with `coarse_graining=pe.CoarseGraining.TIME_SHIFT`.
- Ship type annotations.

### Differences from 2.x in the new API

- The default tolerance of sample entropy is 0.2 standard deviations, not 0.1.
- `sample_entropy` returns one number, SampEn(m, r). `m` is one less than the `sample_length` of 2.x.
- Refined composite sample entropy returns inf, not NaN, if templates of m samples match but no templates of m + 1
  samples do.
- A series with NaN or infinity, or one that is too short, raises an error.
- A boolean setting such as `normalize` takes `True` or `False`. Other values raise `TypeError`.
- A masked value in a series, in counts or in probabilities raises an error. `NaT` and text raise one in a measure of
  numbers. `shannon_entropy` counts them as symbols, and `time_delay_embedding` keeps them in its windows.

## 2.3.0 (2026-09-20)

### Features

- entropy: add refined composite multiscale entropy (`rcmse`)
- entropy: add fuzzy entropy (`fuzzy_entropy`)
- entropy: add dispersion entropy (`dispersion_entropy`)

## 2.2.0 (2026-09-15)

### Features

- build: add support for Python 3.15

### BREAKING CHANGE

- build: remove support for Python 3.9

### Refactor

- build: replace Black with Ruff formatting and update development dependencies

## 2.1.0 (2025-11-26)

### Features

- build: add support for Python 3.14

## 2.0.0 (2025-07-04)

## 1.0.0 (2024-07-06)

### BREAKING CHANGE

- remove deprecated function `_embed`

### Refactor

- update ruff lint rules and fix tests
- use `math.factorial` instead of `np.math.factorial`

## 0.9.0 (2023-12-20)

### BREAKING CHANGE

- remove support of python 3.8

## 0.8.5 (2023-09-27)

- build: add support for Python 3.11
- build: add support for Python 3.12

## 0.8.4 (2023-06-18)

### Refactor

- **entropy.py**: refactoring of all functions and docstrings

## 0.8.3 (2023-06-09)

### Fix

- use 1d vector for cmse output (#21)

### Perf

- **entropy.py**: improvements to calculation of shannon_entropy

## 0.8.2 (2023-06-05)

## 0.8.1 (2023-06-05)

## 0.8.0 (2023-06-04)

### Refactor

- major cleanup of the repository with new ci/cd and updates to build and dependencies

## 0.7.1

- Minor changes to `setup.py` to make the project's page nice

## 0.7.0

- [#19](https://github.com/nikdon/pyEntropy/pull/19) - `weighted_permutation_entropy`

## 0.6.0

- [#15](https://github.com/nikdon/pyEntropy/pull/15) - Sample entropy ignores last `M` values (thanks @CSchoel)

## 0.5.0

Due to changes to `permutation_entropy` this release might break compatibility with previous versions.

This release introduces improvements to `permutation_entropy` (thanks @raphaelvallat)

- Changed signature of the `def permutation_entropy(time_series, m, delay)` to `def permutation_entropy(time_series, order=3, delay=1, normalize=False)`
- Increased speed of the `permutation_entropy`
- Changed the log base from 10 to 2 in `permutation_entropy` (as per Band and Pompe 2002)
- Added normalization to the `permutation_entropy`
- Default value for the `permutation_entropy` are changed
- More tests
- Cleanup of docs with PEP8 and NumpyDoc
