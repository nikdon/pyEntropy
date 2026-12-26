# Compose a measure

Most named functions, such as {func}`~pyentrp.permutation_entropy`, run in two steps. A **statistic** reads the series,
and a **functional** turns the value of the statistic into a number. You compose a measure by choosing the two parts
yourself.

Compose a measure to apply a different formula to the same patterns, to get several results at once or to analyze
several time scales. If a named function already gives your number for one series, call that function.

The examples use white noise:

```{testcode}
from functools import partial

import numpy as np
import pyentrp as pe

x = np.random.default_rng(42).standard_normal(1000)
```

## 1. Take the two steps by hand

An ordinal pattern is the rank order of the samples in a short window. For permutation entropy, you count the patterns
of the series and then take the Shannon entropy of the counts. {func}`~pyentrp.compute_statistic` runs the first step,
and {func}`~pyentrp.shannon` runs the second:

```{testcode}
patterns = pe.compute_statistic(x, pe.OrdinalPatterns(order=3))  # step 1: the statistic
print(patterns.counts)
print(round(pe.shannon(patterns), 4))  # step 2: the functional
print(round(pe.permutation_entropy(x, order=3), 4))  # both steps in one call
```

```{testoutput}
[190 161 159 168 171 149]
2.5808
2.5808
```

`patterns` is a {class}`~pyentrp.Distribution`. It holds how often each of the 6 patterns of 3 samples occurs.

## 2. Put the parts into a Measure

A {class}`~pyentrp.Measure` stores the two parts. Call it with a series to run both steps:

```{testcode}
measure = pe.Measure(pe.OrdinalPatterns(order=3), pe.shannon)
print(round(measure(x), 4))
```

```{testoutput}
2.5808
```

Pass the functional itself, `pe.shannon`, without parentheses. The measure calls it later.

In the diagram, each box is a type of data and each arrow is a function:

```mermaid
flowchart LR
    S["series"] -->|"OrdinalPatterns (statistic)"| D["Distribution"]
    D -->|"shannon (functional)"| N["number"]
    S -->|"permutation_entropy"| N
```

Both paths from the series to the number give the same result. In category theory, such a diagram is said to commute. A
`Measure` stores the two arrows of the path through `Distribution`.

## 3. Change one part

Settings of the statistic are its arguments, such as `order=`. Settings of the functional go into `functools.partial`,
which returns the function with those settings filled in:

```{testcode}
longer = pe.Measure(pe.OrdinalPatterns(order=4), pe.shannon)
scaled = pe.Measure(pe.OrdinalPatterns(order=3), partial(pe.shannon, normalize=True))
renyi = pe.Measure(pe.OrdinalPatterns(order=3), partial(pe.renyi, q=2))
dispersion = pe.Measure(pe.DispersionPatterns(classes=6), pe.shannon)

for measure in (longer, scaled, renyi, dispersion):
    print(round(measure(x), 4))
```

```{testoutput}
4.5718
0.9984
2.5766
7.5687
```

## Choose parts that fit together

A functional accepts only one kind of value. Two arrows connect only if the second starts in the box where the first
ends:

```mermaid
flowchart LR
    S["series"] -->|"OrdinalPatterns"| D["Distribution"]
    S -->|"DispersionPatterns"| D
    S -->|"TemplateMatching"| T["TemplateMatches"]
    D -->|"shannon"| N["number"]
    D -->|"renyi"| N
    T -->|"entropy_rate"| N
```

No arrow labeled `shannon` starts at `TemplateMatches`, so `shannon` does not fit `TemplateMatching`. The table lists
every statistic of the library. Choose the functional from the row of your statistic:

| Statistic | Functionals that fit |
|---|---|
| {class}`~pyentrp.OrdinalPatterns` without weights, {class}`~pyentrp.DispersionPatterns`, {class}`~pyentrp.SlopePatterns`, {class}`~pyentrp.DistanceHistogram` | {func}`~pyentrp.shannon`, {func}`~pyentrp.renyi`, {func}`~pyentrp.tsallis`, {func}`~pyentrp.disequilibrium`, {func}`~pyentrp.jensen_shannon_complexity`, {func}`~pyentrp.miller_madow`, {func}`~pyentrp.chao_shen` |
| {class}`~pyentrp.OrdinalPatterns` with weights, {class}`~pyentrp.PowerSpectrum`, {class}`~pyentrp.SingularSpectrum`, {class}`~pyentrp.WaveletEnergy` | {func}`~pyentrp.shannon`, {func}`~pyentrp.renyi`, {func}`~pyentrp.tsallis`, {func}`~pyentrp.disequilibrium`, {func}`~pyentrp.jensen_shannon_complexity` |
| {class}`~pyentrp.TemplateMatching`, {class}`~pyentrp.FuzzyTemplateMatching`, {class}`~pyentrp.TemplatewiseMatching` | {func}`~pyentrp.entropy_rate` |

The statistics in the first two rows give a {class}`~pyentrp.Distribution`. The statistics in the last row give the
results of comparing templates, which are short windows of the series.

## Find the parts of a named function

With default settings, each measure below returns the same number as the named function next to it. Copy a line, then
change one part:

```{testcode}
same_as = {
    pe.permutation_entropy: pe.Measure(pe.OrdinalPatterns(), pe.shannon),
    pe.weighted_permutation_entropy: pe.Measure(pe.OrdinalPatterns(order=2, weights=pe.VarianceWeights()), pe.shannon),
    pe.amplitude_aware_permutation_entropy: pe.Measure(pe.OrdinalPatterns(weights=pe.AmplitudeWeights()), pe.shannon),
    pe.statistical_complexity: pe.Measure(pe.OrdinalPatterns(), pe.jensen_shannon_complexity),
    pe.dispersion_entropy: pe.Measure(pe.DispersionPatterns(), pe.shannon),
    pe.reverse_dispersion_entropy: pe.Measure(pe.DispersionPatterns(), pe.disequilibrium),
    pe.slope_entropy: pe.Measure(pe.SlopePatterns(), pe.shannon),
    pe.spectral_entropy: pe.Measure(pe.PowerSpectrum(), pe.shannon),
    pe.svd_entropy: pe.Measure(pe.SingularSpectrum(), pe.shannon),
    pe.wavelet_entropy: pe.Measure(pe.WaveletEnergy(), pe.shannon),
    pe.distribution_entropy: pe.Measure(pe.DistanceHistogram(), partial(pe.shannon, normalize=True)),
    pe.sample_entropy: pe.Measure(pe.TemplateMatching(), pe.entropy_rate),
    pe.fuzzy_entropy: pe.Measure(pe.FuzzyTemplateMatching(), pe.entropy_rate),
    pe.approximate_entropy: pe.Measure(pe.TemplatewiseMatching(), pe.entropy_rate),
}
print(all(np.isclose(function(x), measure(x)) for function, measure in same_as.items()))
```

```{testoutput}
True
```

Six named functions have no separate statistic: {func}`~pyentrp.shannon_entropy`, {func}`~pyentrp.bubble_entropy`,
{func}`~pyentrp.corrected_conditional_entropy`, {func}`~pyentrp.cosine_similarity_entropy`,
{func}`~pyentrp.lempel_ziv_complexity` and {func}`~pyentrp.range_entropy`. Call them directly. For several time scales,
pass the function as `func=` to `multiscale`, `composite_multiscale` or `hierarchical`. Fill in a required setting with
`partial`, as in `func=partial(pe.bubble_entropy, m=3)`. `refined_composite_multiscale` does not take `func=`.

## Get several results at once

Pass a dict of functionals. The statistic runs once, and the result is a dict with the same names:

```{testcode}
features = pe.Measure(
    pe.OrdinalPatterns(order=3),
    {"shannon": pe.shannon, "renyi": partial(pe.renyi, q=2), "complexity": pe.jensen_shannon_complexity},
)
print({name: round(value, 4) for name, value in features(x).items()})
```

```{testoutput}
{'shannon': 2.5808, 'renyi': 2.5766, 'complexity': 0.0016}
```

## Analyze several time scales

At scale k, {func}`~pyentrp.multiscale` averages each block of k samples and applies your measure to the shorter series.
Pass the measure as `measure=`:

```{testcode}
sampen = pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate)
print(pe.multiscale(x, measure=sampen, scales=range(1, 6)).round(2))
print(pe.multiscale(x, func=pe.sample_entropy, scales=range(1, 6)).round(2))
```

```{testoutput}
[2.2  1.97 1.6  1.65 1.5 ]
[2.2  2.27 2.09 2.13 2.55]
```

The two results differ because of the tolerance. Two templates match when all their samples differ by less than the
tolerance. The measure computes the tolerance once, from `x`. A function passed as `func=` computes a new tolerance from
each shorter series.

{func}`~pyentrp.composite_multiscale`, {func}`~pyentrp.refined_composite_multiscale` and
{func}`~pyentrp.hierarchical` also take `measure=`. At each scale, `refined_composite_multiscale` combines the values of
the statistic from several shorter series before it applies the functional. `PowerSpectrum`, `SingularSpectrum`,
`WaveletEnergy`, `DistanceHistogram` and `TemplatewiseMatching` have no built-in way to combine values. For them, use
`composite_multiscale`, which averages the results, or [pass your own `pool=`](use-your-own-function.md#pool-values).

## Write your own functional

Any function that takes the value of the statistic and returns a number is a functional:

```{testcode}
def missing(distribution):
    """Return the share of the patterns that never occur."""
    return 1 - distribution.support_size / distribution.total_outcomes


print(round(pe.Measure(pe.OrdinalPatterns(order=6), missing)(x), 4))
```

```{testoutput}
0.2319
```

Of the 720 patterns of 6 samples, 23% never occur in `x`. To write your own statistic, see [Use your own
function](use-your-own-function.md#use-your-own-statistic).

## Fix an error

A functional that does not fit the value of the statistic raises an error when you call the measure, not when you build
it. A type checker such as pyright reports some of these mismatches earlier, such as `pe.shannon` after
`TemplateMatching`.

| Message | Cause and fix |
|---|---|
| `'TemplateMatches' object has no attribute 'probabilities'` | A functional of a distribution got template matches. Use `pe.entropy_rate`. |
| `'Distribution' object has no attribute 'entropy_rate'` | `pe.entropy_rate` got a distribution. Use a functional such as `pe.shannon`. |
| `This estimator needs observation counts, not weights.` | The distribution holds weights, not counts. Choose a functional from the second row of the table above. |
| `statistic must be a function of a series or an object with a fit method.` | You passed the class. Write `pe.OrdinalPatterns()`, with parentheses. |
| `functional must be a function of the value of the statistic, or a dict of such functions.` | You called the functional. Write `pe.shannon`, without parentheses. |
| `measure= takes a Measure` | You passed a function as `measure=`. Pass it as `func=`. |

[Composition](../explanation/composition.md) explains the design in more detail.
