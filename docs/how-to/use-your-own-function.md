# Use your own function in a multiscale analysis

There are two ways, from the simplest to the most flexible:

1. Pass a function of a series with `func=`. It evaluates each derived series on its own.
2. Build a measure and pass it with `measure=`. A {class}`~pyentrp.Measure` is a statistic, which is a function of a
   series, and a functional, which turns the value of the statistic into a number. Either part can be your own.

[Composition](../explanation/composition.md) explains the terms.

## Pass a function with func=

Each call of the function receives one coarse-grained series and returns a number. Pass the parameters of the function
with `functools.partial` or a wrapper.

```{testcode}
from functools import partial

import numpy as np
import pyentrp as pe

x = np.random.default_rng(42).standard_normal(1000)
print(pe.multiscale(x, func=np.std, scales=range(1, 6)).round(2))
print(pe.hierarchical(x, func=np.std, depth=3).round(2))
print(pe.multiscale(x, func=partial(np.percentile, q=90), scales=range(1, 5)).round(2))
```

```{testoutput}
[0.99 0.75 0.59 0.53 0.46]
[0.97 0.73 0.64 0.53 0.5  0.43 0.47]
[1.25 0.87 0.71 0.63]
```

The first two lines are the standard deviation at scales 1 to 5 and at the 7 nodes of a hierarchical tree of depth 3.
The third line is the 90th percentile at scales 1 to 4. A function passed with `func=` receives a writable copy of
each derived series with its dtype preserved. At scale 1, integer inputs stay integers. For arithmetic that needs
floating point, convert inside the callback, for example with `func=lambda s: np.ptp(s.astype(float))`.
{func}`~pyentrp.refined_composite_multiscale` combines values of a statistic. Pass it a measure and, for your own
statistic, a [pooling function](#pool-values).

A function passed with `func=` sees only the derived series. Its defaults that depend on the data are computed again for
each series. For sample entropy, the default tolerance is then 0.2 standard deviations of that series, whereas a
measure keeps the tolerance of the original series:

```{testcode}
sampen = pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate)
scales = range(1, 6)

print(pe.multiscale(x, measure=sampen, scales=scales).round(2))
print(pe.multiscale(x, func=partial(pe.sample_entropy, m=2), scales=scales).round(2))
```

```{testoutput}
[2.2  1.97 1.6  1.65 1.5 ]
[2.2  2.27 2.09 2.13 2.55]
```

Averaging reduces the standard deviation of white noise. A tolerance that is computed again is narrower at higher scales
and gives fewer matches.

## Use your own functional

`pe.Measure(statistic, function)` applies your function to the value of a statistic. A dict of named functions returns
several results from one value:

```{testcode}
def forbidden(distribution):
    """Return the share of the ordinal patterns that never occur."""
    return 1 - distribution.support_size / distribution.total_outcomes


features = pe.Measure(
    pe.OrdinalPatterns(order=4),
    {"H": partial(pe.shannon, normalize=True), "H2": partial(pe.renyi, q=2), "missing": forbidden},
)

sine = np.sin(2 * np.pi * np.arange(1000) / 50) + 0.05 * x
profiles = pe.multiscale(np.stack([x, sine]), measure=features, scales=[1, 2, 4], axis=-1)
print(profiles["H"].round(2))
print(profiles["missing"].round(2))
```

```{testoutput}
[[1.   0.99 0.99]
 [0.67 0.5  0.57]]
[[0.   0.   0.  ]
 [0.   0.08 0.5 ]]
```

Each name gives an array. With an explicit time `axis`, each series of the batch gets its own analysis, and the scale
axis is added last. Pass options to your own function with `functools.partial`.

## Use your own statistic

A statistic can be any function of a series. The functional receives its value. The function gets a writable copy of
each series with its dtype preserved.

```{testcode}
def turning_points(s):
    up = np.diff(s) > 0
    return np.array([np.count_nonzero(up[1:] != up[:-1]), len(up) - 1])


def share(counts):
    return counts[0] / counts[1]


turns = pe.Measure(turning_points, share)
print(pe.multiscale(x, measure=turns, scales=range(1, 6)).round(3))
```

```{testoutput}
[0.66  0.667 0.616 0.661 0.687]
```

A statistic can also return a {class}`~pyentrp.Distribution`, made with `pe.Distribution.from_counts(counts)`. Every
information measure then applies to it. Pass `outcome_space=` to name the definition of the outcomes if such
distributions are to be pooled.

## Pool values

{func}`~pyentrp.refined_composite_multiscale` combines the values of the statistic on the coarse-grained series with
offsets 0 to k - 1 into one before it applies the functional. Pass `pool=`, a function that takes the list of values and
returns one value. Counts are added, so `sum` is enough for the measure above:

```{testcode}
print(pe.refined_composite_multiscale(x, measure=turns, scales=range(1, 6), pool=sum).round(3))
```

```{testoutput}
[0.66  0.669 0.638 0.671 0.688]
```

Any function of a list works. Here the statistic is the standard deviation, and the pooled value is the mean of the
standard deviations:

```{testcode}
spread = pe.Measure(np.std, float)
print(pe.refined_composite_multiscale(x, measure=spread, scales=range(1, 6), pool=np.mean).round(3))
```

```{testoutput}
[0.989 0.729 0.598 0.518 0.463]
```

Distributions can be pooled with {func}`~pyentrp.mean_distribution`, which gives each series the same weight, or
{func}`~pyentrp.pooled_counts`, which adds counts. The statistics of the library that work with the refined method have
a usual pooling function, and `pool=` replaces it.

## Weight the windows of ordinal patterns

{class}`~pyentrp.OrdinalPatterns` takes `weights=`, a function of the series, the order and the delay that returns one
finite nonnegative weight for each window. The example weights each window by the difference between its largest and
smallest sample:

```{testcode}
def range_weights(s, order, delay):
    windows = pe.time_delay_embedding(s, m=order, delay=delay)
    return np.ptp(windows, axis=1).astype(float)


measure = pe.Measure(pe.OrdinalPatterns(order=3, weights=range_weights), pe.shannon)
print(pe.multiscale(x, measure=measure, scales=range(1, 4)).round(3))
```

```{testoutput}
[2.577 2.582 2.573]
```

## Calibrate on the original series

A function of a series sees only the derived series. For a setting that comes from the original series, write a class
with a `fit` method. `fit` takes the original series and returns a {class}`~pyentrp.FittedStatistic`. Its `compute`
function takes each {class}`~pyentrp.DerivedSeries` and returns the value of the statistic, and `pool` is the usual way
to pool these values. Set `location_invariant=True` if adding a constant to the series leaves the value unchanged: the
multiscale functions can then coarse-grain large integers without rounding them away. The class needs no base class. The example counts the samples at or above the mean of the original
series:

```{testcode}
from dataclasses import dataclass


@dataclass(frozen=True)
class AboveMean:
    """Count the samples below and above the mean of the original series."""

    def fit(self, original):
        threshold = original.mean()

        def compute(derived):
            high = np.count_nonzero(derived.series >= threshold)
            return np.array([len(derived.series) - high, high])

        return pe.FittedStatistic(compute, pool=sum)


def entropy_of_counts(counts):
    return pe.shannon(pe.Distribution.from_counts(counts))


measure = pe.Measure(AboveMean(), entropy_of_counts)
y = [0, 0, 0, 2, 2, 11]
print(pe.refined_composite_multiscale(y, measure=measure, scales=[2]).round(4))
```

```{testoutput}
[0.7219]
```

The two coarse-grained series at scale 2 give the counts `[2, 1]` and `[2, 0]`. The entropy of their sum, `[4, 1]`, is
the refined estimate.

`derived.series` is read-only. A `DerivedSeries` also has the coordinates of the series: `scale` (input samples per
derived sample), `kind`, `offset` and `position`. The statistic below needs the sampling frequency of the derived
series:

```{testcode}
@dataclass(frozen=True, kw_only=True)
class PeakFrequency:
    """Find the frequency with the most power. `fs` is the sampling frequency of the original series."""

    fs: float

    def fit(self, original):
        def compute(derived):
            power = np.abs(np.fft.rfft(derived.series - np.mean(derived.series))) ** 2
            return np.argmax(power) * self.fs / derived.scale / len(derived.series)

        return pe.FittedStatistic(compute, min_length=2)


t = np.arange(1000) / 100  # 100 samples per second
wave = np.sin(2 * np.pi * 5 * t)
print(pe.multiscale(wave, measure=pe.Measure(PeakFrequency(fs=100), float), scales=[1, 2, 4]))
```

```{testoutput}
[5. 5. 5.]
```

## Build a statistic from the parts of the library

A statistic of your own can use the tools that the statistics of the library use.
[Functions and classes](../reference/functions.md#building-blocks) lists them with their import paths, and
[Architecture](../explanation/architecture.md) shows where they are.

The first statistic counts patterns of symbols. A symbol says whether a sample is above the median of the original
series. `window_codes` numbers each window of symbols, and `pattern_distribution` counts the numbers. The result is a
{class}`~pyentrp.Distribution`, so every function of a distribution applies to it:

```{testcode}
from pyentrp.distributions.patterns import pattern_distribution, window_codes


@dataclass(frozen=True, kw_only=True)
class MedianPatterns:
    """Patterns of `length` samples, each above the median of the original series or not."""

    length: int = 3

    def fit(self, original):
        median = float(np.median(original))
        outcome_space = ("median patterns", self.length, median)

        def compute(derived):
            symbols = (derived.series > median).astype(np.int64)
            codes = window_codes(symbols, 2, self.length, 1)  # 2 symbols, delay 1
            return pattern_distribution(codes, None, 2**self.length, outcome_space)  # None: no weights

        return pe.FittedStatistic(compute, min_length=self.length, pool=pe.mean_distribution)


measure = pe.Measure(MedianPatterns(), partial(pe.shannon, normalize=True))
print(round(measure(x), 4), round(measure(sine), 4))
print(pe.refined_composite_multiscale(sine, measure=measure, scales=[1, 2, 4]).round(4))
```

```{testoutput}
0.9979 0.4913
[0.4913 0.5944 0.7382]
```

`outcome_space` names the definition of the outcomes. Include each fitted setting, here the median, so that
distributions with different definitions cannot be pooled.

The second statistic counts template matches. `fit_matching` calibrates the tolerance on the original series and returns
the `FittedStatistic`. It calls `compute` with each derived series as floats, and with the tolerance. `count_matches`
returns the number of template matches for each length up to m. The value is the number of matches of length m, and the
number of all pairs of templates:

```{testcode}
from pyentrp.template_matching.search import count_matches
from pyentrp.template_matching.tolerance import fit_matching


@dataclass(frozen=True, kw_only=True)
class TemplateMatchCounts:
    """Count the pairs of templates of `m` samples that match, and all pairs."""

    m: int = 2

    def fit(self, original):
        def compute(x, tolerance):
            templates = len(x) - self.m + 1
            return np.array([count_matches(x, self.m, tolerance)[self.m], templates * (templates - 1) / 2])

        return fit_matching(original, pe.StandardDeviationTolerance(0.2), compute, min_length=self.m + 1, pool=sum)


recurrence = pe.Measure(TemplateMatchCounts(), share)  # share is defined above
print(round(recurrence(x), 4), round(recurrence(sine), 4))
print(pe.composite_multiscale(sine, measure=recurrence, scales=[1, 2, 4]).round(4))
```

```{testoutput}
0.0129 0.0902
[0.0902 0.0753 0.0577]
```

These names are stable. A statistic that you want to add to the library follows the [checklists for
contributors](../contributing.md#add-to-the-library).

## Send a measure to another process

A measure can be pickled if its statistic and its functionals can. For a process pool, define your functions and classes
at the top level of a module, not inside another function, and do not use a lambda:

```{testcode}
import pickle

measure = pe.Measure(np.ptp, float)
print(pickle.loads(pickle.dumps(measure)) == measure)
```

```{testoutput}
True
```

## Short series

The package calls your function at every scale, even if only one sample remains. For one sample `np.std` returns 0.0,
which is not a meaningful estimate. **Return `float("nan")` if the series is too short for your function:**

```{testcode}
def lag1(s):
    if len(s) < 10:
        return float("nan")
    return float(np.corrcoef(s[:-1], s[1:])[0, 1])


y = np.sin(2 * np.pi * np.arange(100) / 50) + 0.5 * x[:100]
print(pe.multiscale(y, func=lag1, scales=range(1, 13)).round(2))
```

```{testoutput}
[0.78 0.8  0.84 0.82 0.79 0.75 0.68 0.58 0.53 0.43  nan  nan]
```

Scales 11 and 12 leave fewer than 10 samples, so their value is `nan`. No warning is issued.

A function can also raise `pe.InsufficientDataError` to mark the affected scale with NaN and a warning. A statistic with
a `fit` method states its shortest series with `min_length` of the `FittedStatistic` instead. Other exceptions propagate
to the caller.

## Functions from other libraries

NumPy functions that return one number, such as `np.std`, work without a wrapper. SciPy functions work in the same way:

```python
from scipy.stats import skew

pe.multiscale(x, func=skew, scales=range(1, 6))
pe.multiscale(x, func=partial(skew, bias=False), scales=range(1, 6))
```

Measures of AntroPy, NeuroKit2 and EntropyHub work too. The examples below use `x` and `partial` from the first example.
Their results come from AntroPy 0.2.3, NeuroKit2 0.3.0 and EntropyHub 2.0.

### Select one number

| The function returns | Example | Pass to the multiscale function |
|---|---|---|
| one number | `ant.sample_entropy`, `ant.perm_entropy` | the function itself |
| a tuple | `nk.entropy_sample` returns the value and a dict | `lambda s: nk.entropy_sample(s)[0]` |
| a tuple of arrays | the first array of `eh.SampEn` has one value per template length up to m | `lambda s: eh.SampEn(s)[0][-1]` |
| an array | | `lambda s: f(s)[0]` |
| a dict | | `lambda s: f(s)["key"]` |

Without the wrapper, a tuple, a dict or an array of several values raises `TypeError`. Wrap an array of one value too:
NumPy deprecates its conversion to a number, and newer versions raise `TypeError`.

Block means are floats. Integers keep their type at scale 1, and at every scale with
`CoarseGraining.TIME_SHIFT`. A function of symbols needs a wrapper that makes the symbols. For example, AntroPy
`lziv_complexity` accepts floats without an error, but its result is then meaningless. Pass `lambda s:
ant.lziv_complexity(s > median)`, where `median = np.median(x)`.

### Pass parameters

Bind the parameters with `partial` or a wrapper. The names differ between libraries. Templates of 2 samples are
`order=2` in AntroPy, `dimension=2` in NeuroKit2 and `m=2` in EntropyHub.

The function receives the samples and uses its bound parameters at every scale.

### Keep one tolerance

These libraries compute a default tolerance from the series that they receive, here each coarse-grained series. Keywords
and `partial` do not change the default. To keep one tolerance, compute it from the original series and pass it:

```{testcode}
tol = float(0.2 * np.std(x))  # the default of pe.sample_entropy
sampen = pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate)  # its default tolerance is tol
print(pe.multiscale(x, measure=sampen, scales=range(1, 6)).round(2))
```

```{testoutput}
[2.2  1.97 1.6  1.65 1.5 ]
```

With that tolerance, the sample entropy of each library reproduces the curve. The first line of AntroPy output uses its
default tolerance and differs:

```{testcode}
:skipif: find_spec("antropy") is None

import antropy as ant

print(pe.multiscale(x, func=ant.sample_entropy, scales=range(1, 6)).round(2))
print(pe.multiscale(x, func=partial(ant.sample_entropy, order=2, tolerance=tol), scales=range(1, 6)).round(2))
```

```{testoutput}
:skipif: find_spec("antropy") is None

[2.2  2.27 2.09 2.13 2.55]
[2.2  1.97 1.6  1.65 1.5 ]
```

```{testcode}
:skipif: find_spec("neurokit2") is None

import neurokit2 as nk

print(pe.multiscale(x, func=lambda s: nk.entropy_sample(s, dimension=2, tolerance=tol)[0], scales=range(1, 6)).round(2))
```

```{testoutput}
:skipif: find_spec("neurokit2") is None

[2.2  1.97 1.6  1.65 1.5 ]
```

```{testcode}
:skipif: find_spec("EntropyHub") is None

import EntropyHub as eh

print(pe.multiscale(x, func=lambda s: eh.SampEn(s, m=2, r=tol)[0][-1], scales=range(1, 6)).round(2))
```

```{testoutput}
:skipif: find_spec("EntropyHub") is None

[2.2  1.97 1.6  1.65 1.5 ]
```

With the same wrappers, {func}`~pyentrp.composite_multiscale` and {func}`~pyentrp.hierarchical` also match this
package. Keep the `float` in `tol`: for `float32` data, AntroPy and EntropyHub reject the NumPy type of the tolerance.

**Repeated values need care.** In this package, a distance equal to the tolerance is not a match. Some libraries count
it as a match, so their curves differ on rounded or integer data. For NeuroKit2 and EntropyHub, pass
`np.nextafter(tol, 0)` instead of `tol`.

Other defaults that depend on the series also change with the scale. An example is `k_max` of NeuroKit2
`fractal_higuchi`, so pass `k_max` explicitly.

### Short series of other libraries

On short series, functions of other libraries raise errors or return `nan`, infinity or an unreliable number. Exceptions other than `InsufficientDataError` end the call. A returned `nan` or infinity stays in the result, and the package adds no warning. Check
the length in the wrapper, as in [Short series](#short-series):

```{testcode}
:skipif: find_spec("EntropyHub") is None

def eh_sampen(s):
    if len(s) < 12:
        return float("nan")
    return eh.SampEn(s, m=2, r=tol)[0][-1]


print(pe.multiscale(x[:100], func=eh_sampen, scales=range(1, 11)).round(2))
```

```{testoutput}
:skipif: find_spec("EntropyHub") is None

[2.02 1.99 1.19 1.34 1.3  0.55 0.98 0.69  nan  nan]
```

Without the length check, scale 10 raises `AssertionError`, and the call returns nothing.
