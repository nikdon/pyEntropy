# Functions and classes

All public names of `pyentrp`, grouped by the package that defines them. Import each name from `pyentrp`.
[Composition](../explanation/composition.md) explains how they fit together, and
[Architecture](../explanation/architecture.md) shows the packages.

## Composition: `measure.py`

This module says what a measure is made of.

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   Measure
   compute_statistic
   Statistic
   FittedStatistic
   DerivedSeries
```

## Compositions: `compositions/`

This package holds established measures as `Measure` objects. Import it with `from pyentrp import compositions`.

```{eval-rst}
.. automodule:: pyentrp.compositions
   :no-members:

.. currentmodule:: pyentrp.compositions
.. autosummary::
   :toctree: generated
   :nosignatures:

   amplitude_aware_permutation_entropy
   approximate_entropy
   complexity_entropy_causality_plane
   dispersion_entropy
   distribution_entropy
   fuzzy_entropy
   permutation_entropy
   renyi_permutation_entropy
   renyi_wavelet_entropy
   reverse_dispersion_entropy
   sample_entropy
   slope_entropy
   spectral_entropy
   statistical_complexity
   svd_entropy
   tsallis_permutation_entropy
   tsallis_wavelet_entropy
   wavelet_entropy
   weighted_permutation_entropy
```

## Measures: `measures/`

This package says what each measure computes from one series.

### Statistics of a distribution

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   OrdinalPatterns
   VarianceWeights
   AmplitudeWeights
   DispersionPatterns
   SlopePatterns
   PowerSpectrum
   SingularSpectrum
   WaveletEnergy
   DistanceHistogram
```

### Statistics of matches

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   TemplateMatching
   FuzzyTemplateMatching
   TemplatewiseMatching
```

### Values of the match statistics

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   TemplateMatches
   FuzzyTemplateMatches
   TemplatewiseMatches
```

### Named measures

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   amplitude_aware_permutation_entropy
   approximate_entropy
   bubble_entropy
   corrected_conditional_entropy
   cosine_similarity_entropy
   dispersion_entropy
   distribution_entropy
   fuzzy_entropy
   lempel_ziv_complexity
   permutation_entropy
   range_entropy
   reverse_dispersion_entropy
   sample_entropy
   shannon_entropy
   slope_entropy
   spectral_entropy
   statistical_complexity
   svd_entropy
   wavelet_entropy
   weighted_permutation_entropy
```

## Choices of settings

A parameter with a few named choices takes one of these enums, such as
`pe.spectral_entropy(x, method=pe.SpectrumMethod.WELCH)`. The value of a member is its name in lower case. A function
also takes that string at run time, but a type checker reports it.

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: base.rst

   BinRule
   CoarseGraining
   DispersionMapping
   RangeMethod
   SlopeFrequency
   SpectrumMethod
   Symbolization
   ToleranceReference
   Wavelet
```

## Kinds and statuses of values

A value of the library says what it was made from, and whether it is usable, with one of these enums. `derived.kind`
tells a statistic what a derived series holds.

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:
   :template: base.rst

   SeriesKind
   DistributionKind
   DistributionStatus
   SampleStatus
   FuzzyStatus
   MultiscaleStatus
```

## Distributions: `distributions/`

This package says how often each outcome occurs.

### Values of outcomes

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   Distribution
   PatternSequence
```

### Functions of a distribution

The first five are information measures, functionals of a distribution. The other four are for few observations:
`miller_madow` applies a bias correction and `chao_shen` an estimator of the entropy, and both return a number.
`additive_smoothing` and `james_stein` estimate probabilities and return a distribution.

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   shannon
   renyi
   tsallis
   jensen_shannon_complexity
   disequilibrium
   miller_madow
   chao_shen
   additive_smoothing
   james_stein
```

### Pooling

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   mean_distribution
   pooled_counts
```

## Template matching: `template_matching/`

This package says how often similar templates repeat: a tolerance, and the entropy rate of template matches.

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   StandardDeviationTolerance
   entropy_rate
```

## Scales: `scales/`

This package says how a measure changes across time scales.

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   multiscale
   composite_multiscale
   refined_composite_multiscale
   hierarchical
   MultiscaleResult
   coarse_grain
```

## Common details: `_common/`

This package handles input and signals. Import its two public names from `pyentrp`.

```{eval-rst}
.. currentmodule:: pyentrp
.. autosummary::
   :toctree: generated
   :nosignatures:

   time_delay_embedding
   InsufficientDataError
```

## Building blocks

These names help to build a statistic of your own, as shown in [Use your own
function](../how-to/use-your-own-function.md#build-a-statistic-from-the-parts-of-the-library).
They are public, but they are not in `pyentrp`. Import each one from its module:

| Import from | Names | Use |
|---|---|---|
| `pyentrp.distributions.patterns` | `window_codes`, `pattern_distribution` | number the windows of symbols, and count the numbers |
| `pyentrp.template_matching.tolerance` | `fit_matching`, `check_tolerance` | calibrate a tolerance on the original series, and check the setting |
| `pyentrp.template_matching.search` | `count_matches`, `count_matches_per_template` | count template matches, in total or for each template |
| `pyentrp.template_matching.search` | `log_match_ratio` | the entropy rate from the counts of matches of length m and m + 1, with its warning |
| `pyentrp.typing` | `Series`, `WindowWeights`, `Tolerance` | annotations for the types in the signatures |
