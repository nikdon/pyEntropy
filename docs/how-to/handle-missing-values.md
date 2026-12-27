# Handle short series, nan and inf

This guide covers series with gaps, results of `nan` or `inf`, scales with too few samples, and constant windows.
[Conventions](../reference/conventions.md) lists the result of each case.

## NaN or infinity in the data

If a series contains NaN or infinity, every measure except {func}`~pyentrp.shannon_entropy` raises `ValueError:
time_series must contain only finite values.` A masked value and `NaT` raise `ValueError` too. To treat the masked
values of a float array as gaps, pass `x.filled(np.nan)` to the function below. One solution is to analyze the longest segment without gaps, which
contains only measured values:

```{testcode}
import warnings

import numpy as np
import pyentrp as pe


def longest_segment(x):
    finite = np.concatenate(([False], np.isfinite(x), [False]))
    edges = np.flatnonzero(finite[1:] != finite[:-1])
    starts, stops = edges[::2], edges[1::2]
    i = np.argmax(stops - starts)
    return x[starts[i] : stops[i]]


x = np.random.default_rng(42).standard_normal(500)
x[100:103] = np.nan
x[320:340] = np.nan
segment = longest_segment(x)
print(len(segment), round(pe.sample_entropy(segment), 2))
```

```{testoutput}
217 2.12
```

Check that the segment is [long enough for the measure](choose-parameters.md#the-length-of-the-series).

**Filling short gaps keeps more samples.** The function below replaces runs of at most `max_gap` NaN values by linear
interpolation. Longer runs remain, and `longest_segment` excludes them:

```{testcode}
def fill_short_gaps(x, max_gap):
    x = np.array(x, dtype=float)
    bad = np.concatenate(([0], np.isnan(x).astype(int), [0]))
    edges = np.flatnonzero(np.diff(bad))
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start <= max_gap and start > 0 and stop < len(x):
            ends = [x[start - 1], x[stop]]
            x[start:stop] = np.interp(np.arange(start, stop), [start - 1, stop], ends)
    return x


print(len(longest_segment(fill_short_gaps(x, max_gap=5))))
```

```{testoutput}
320
```

The function fills the gap of 3 samples and leaves the gap of 20 samples, so the longest segment grows from 217 to 320
samples.

Interpolated samples are smoother than measured samples, so **filling lowers the entropy**. The sample entropy of a
simulated sine wave of 1,000 samples with a little noise is 0.71. If 5%, 20% and 50% of the samples are filled, in gaps
of 1 to 5 samples, the value decreases by about 0.02, 0.1 and 0.2. Fill at most about 5% of the samples, and a similar
share in every series of a comparison.

**Do not delete NaN samples and join the remaining segments.** The joined series contains neighbors that were not
neighbors in the recording. In the same example, deletion raises the sample entropy by about 0.06 at 20% missing samples
and by 0.2 at 50%.

## inf or nan from sample entropy

Sample entropy is defined only if templates of `m + 1` samples match. It returns `inf` if templates of `m` samples match
but no templates of `m + 1` samples do. It returns `nan` if no templates match at all. Both cases issue a
`RuntimeWarning`. With 50 samples of white noise, they occur in about three of ten realizations.

```{testcode}
x = np.random.default_rng(5).standard_normal(50)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    print(pe.sample_entropy(x))
print(caught[0].category.__name__)
```

```{testoutput}
inf
RuntimeWarning
```

Use a longer series if possible. Otherwise relax the matching criterion: the series above gives 2.34 with `m=1` and 1.39
with `tolerance=0.3 * np.std(x)`. Use the same parameters for every series of a comparison, because values for different
`m` or tolerance are not comparable. Do not replace `inf` by a finite number. An infinite value means that no templates
of `m + 1` samples match, so the series is too short for these parameters.

## Scales that are too short

If the coarse-grained series at a scale is shorter than the minimum length of the measure, the value is `nan` and one
`RuntimeWarning` is issued. If the coarse-grained series is just long enough, the value is finite but meaningless. For
example, permutation entropy with the default `order=3` needs 3 samples. With 30 samples, {func}`~pyentrp.multiscale`
returns 0.0 at scales 8 to 10, where only 3 samples remain. [Choose the largest scale](choose-parameters.md#scales) by
the number of remaining samples.

Sample entropy also returns `inf` at a scale without matches. {func}`~pyentrp.refined_composite_multiscale` pools the
match counts of all coarse-grained series at a scale and is therefore rarely undefined. For one realization of white
noise with 80 samples, `composite_multiscale` returns `2.4 1.98 1.93 inf inf nan` at scales 1 to 6. The refined function
returns `2.4 1.98 1.99 1.85 2.01 0.69`. The two functions are different estimators, so do not mix their values in one
comparison.

## Constant windows

A constant window, for example from a stuck sensor or a saturated channel, gives the value of a perfectly regular signal
without a warning. The value is 0 for every measure except reverse dispersion entropy, for which it is the maximum.
Detect constant windows before computing the measures, and treat their values as missing:

```{testcode}
x = np.random.default_rng(1).standard_normal(1000)
x[300:500] = x[300]  # the sensor sticks for 200 samples
windows = np.lib.stride_tricks.sliding_window_view(x, 200)[::100]
print([round(pe.sample_entropy(w), 2) for w in windows])
print([round(float(np.mean(np.diff(w) == 0)), 2) for w in windows])
```

```{testoutput}
[2.36, 2.21, 0.03, 0.0, 0.06, 2.28, 2.18, 2.27, 2.37]
[0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]
```

The first line is the sample entropy of each window. The second line is the share of samples that equal the preceding
sample. The constant window gives 0.0. The two half-constant windows give values near 0 although their range is not
zero, so the test `np.ptp(w) == 0` detects only the constant window. Derive a threshold for repeated values from clean
windows, because rounded data also contain repeated values. The constant segment lowers the sample entropy of the whole
series from 2.19 to 0.22.

## Turn a warning into an error, or silence it

Python shows a `RuntimeWarning` only once per code location and message, so a loop hides repeated warnings. To stop at
the first warning:

```{testcode}
x = np.random.default_rng(5).standard_normal(50)
with warnings.catch_warnings():
    warnings.simplefilter("error", RuntimeWarning)
    try:
        pe.sample_entropy(x)
    except RuntimeWarning as warning:
        print("stopped:", type(warning).__name__)
```

```{testoutput}
stopped: RuntimeWarning
```

For a whole program, use `python -W error::RuntimeWarning script.py`. To continue instead, ignore the warnings and test
the results with `np.isfinite`. To silence a single message, match the beginning of its text:

```python
warnings.filterwarnings("ignore", message="No templates of m")
```
