# Choose the parameters

This guide recommends a starting value for each main parameter and describes the effect of values that are too small or
too large. It also shows how to test the robustness of a conclusion.

| Parameter | Used by | Start with | Too small | Too large |
|---|---|---|---|---|
| `m` | sample, approximate, fuzzy entropy | 2 | templates carry little information | `inf` or `nan` |
| `m` | dispersion entropy | 3 | only two samples in a pattern | too few samples per pattern |
| `tolerance` | the same | 0.2 standard deviations | `inf`, `nan` or large values | values near 0 |
| `order` | permutation entropy and related | 3 | only two patterns, up and down | too few samples per pattern |
| `delay` | ordinal and dispersion patterns | 1 | noise determines the order | at a multiple of the period, the noise alone determines the order |
| `classes` | dispersion entropy | 3 | little information about the amplitude | too few samples per pattern |
| `scale` | multiscale functions | see below | | erratic values, `inf` or `nan` |

## Test the robustness of a conclusion

State the conclusion first, for example "the recording at night has a lower entropy than the recording by day". Compute
the measure for a range of parameter values around the chosen one, for every series in the comparison. If the conclusion
holds over the whole range, report the chosen value. If it does not hold, report that result and check the length of the
series.

The examples use two series of 1,000 samples. `regular` is a sine wave with a little noise, and `white` is white noise.
The conclusion under test is that `regular` has the lower entropy.

```{testcode}
import numpy as np
import pyentrp as pe

t = np.arange(1000)
rng = np.random.default_rng(42)
white = rng.standard_normal(1000)
regular = np.sin(2 * np.pi * t / 50) + 0.1 * rng.standard_normal(1000)


def sweep(measure, name, values, **fixed):
    for v in values:
        a = measure(regular, **{name: v}, **fixed)
        b = measure(white, **{name: v}, **fixed)
        print(f"{name}={v:<3} regular: {a:.2f}   white: {b:.2f}")
```

## The length of the series

A short series does not contain every possible pattern, so the entropy of its patterns is too low.

- **Permutation and dispersion entropy** need about 10 samples per possible pattern: `10 * order!` or
  `10 * classes ** m` samples. The normalized value for white noise is then 0.99, close to the maximum of 1. With half
  as many samples it is 0.97, and with one sample per pattern it lies between 0.8 and 0.9.
- **Sample entropy** needs at least 200 samples for `m=2` and 500 for `m=3`. The standard deviation across realizations
  of white noise is then about 0.2 nats. A standard deviation of 0.05 nats or less requires about 1,000 samples with
  `m=2`. With 50 samples, the value is undefined for about three of ten realizations.

The recommended lengths are derived from white noise, in which all patterns are equally probable. Regular signals
contain fewer patterns and need fewer samples. For ordinal patterns, the number of embedding vectors (windows) is
`n - (order - 1) * delay`, so a longer delay requires more samples. In every case, compare only series of the same
length.

## m

For the template-matching measures, start with `m=2`. In this example `m=1` gives values within 0.1 nats of the values
for `m=2` and needs fewer samples, but shorter templates carry less information. Longer templates match less often. For
1,000 samples of white noise, 6 of 20 realizations give `inf` with `m=5`, and 18 of 20 with `m=6`. The conclusion holds
for `m` from 1 to 4. For `m=5` the value of `white` is `inf`, so no comparison is possible.

## tolerance

Start with the default, 0.2 standard deviations of the series:

| Tolerance (standard deviations) | `regular` (nats) | `white` (nats) |
|---|---|---|
| 0.05 | 2.01 | 3.48 |
| 0.2 | 0.70 | 2.20 |
| 1.0 | 0.09 | 0.64 |

The conclusion holds for all three tolerances, but the difference decreases from 1.5 to 0.55 nats. Report the tolerance
together with the entropy. A small tolerance on a short series gives few matches. With 200 samples and a tolerance of
0.05 standard deviations, 11 of 20 realizations of white noise give `inf` or `nan`.

**One tolerance per recording, or one for all recordings?** The default is proportional to the standard deviation of
each series, so the result does not depend on the amplitude. The default is appropriate if amplitude differences are
irrelevant, for example if two sensors have different gains. If amplitude differences are relevant, compute one
tolerance and use it for every recording. In the example, `shaky` is `calm` multiplied by three:

```{testcode}
gen = np.random.default_rng(42)
calm = np.sin(2 * np.pi * t / 50) + 0.5 * gen.standard_normal(1000)
shaky = 3 * calm
tolerance = 0.2 * np.std(calm)

for name, x in [("calm", calm), ("shaky", shaky)]:
    default = pe.sample_entropy(x, m=2)
    fixed = pe.sample_entropy(x, m=2, tolerance=tolerance)
    print(f"{name:6s} default: {default:.2f}   fixed: {fixed:.2f}")
```

```{testoutput}
calm   default: 1.79   fixed: 1.79
shaky  default: 1.79   fixed: 2.80
```

With the default tolerance the two values are equal. With the fixed tolerance `shaky` has the higher entropy, by at
least 0.8 nats in each of 30 realizations. Derive a fixed tolerance from a reference recording or from the noise level
of the sensor, not from the recordings under comparison.

## order

Start with `order=3`.

```{testcode}
sweep(pe.permutation_entropy, "order", [2, 3, 5, 6, 7], normalize=True)
```

```{testoutput}
order=2   regular: 1.00   white: 1.00
order=3   regular: 0.97   white: 1.00
order=5   regular: 0.83   white: 0.99
order=6   regular: 0.73   white: 0.94
order=7   regular: 0.64   white: 0.79
```

With `order=2` only two patterns exist, up and down, and both series give 1.00. Orders 6 and 7 have 720 and 5,040
possible patterns, too many for 1,000 samples: white noise gives 0.94 and 0.79. `regular` still has the lower entropy,
but a value below 1 no longer indicates structure. Values for different orders are not comparable. For 1,000 samples,
`order=5` is about the largest usable order.

## delay

Start with `delay=1`. The period of the sine wave in the example is 50 samples.

```{testcode}
sweep(pe.permutation_entropy, "delay", [1, 5, 25, 50], order=3, normalize=True)
```

```{testoutput}
delay=1   regular: 0.97   white: 1.00
delay=5   regular: 0.76   white: 1.00
delay=25  regular: 0.82   white: 1.00
delay=50  regular: 1.00   white: 1.00
```

With `delay=1` the noise determines the order of most neighboring samples, and `regular` is close to white noise (0.97).
With `delay=5`, a tenth of the period, the sine wave dominates (0.76). With `delay=50` all samples in a window have the
same phase, so only the noise determines their order and both series give 1.00. Avoid delays that are a multiple of a
period in the data.

## classes

Start with `classes=3`. The conclusion holds from 2 to 6 classes, so a small number of classes has little effect in this
example. With 10 classes and `m=3` there are 1,000 possible patterns, as many as samples, and white noise gives
0.91. Limit the number of classes according to [the length of the series](#the-length-of-the-series).

## scale

At scale k the coarse-grained series has `n // k` samples. Apply the recommendations for [the length of the
series](#the-length-of-the-series) to this number. The default scale of 20 requires 4,000 samples for sample entropy
with `m=2`.

With 1,000 samples of white noise, scale 5 leaves 200 samples, and the values at scales 1 to 5 form a smooth curve: 2.2,
1.97, 1.6, 1.65, 1.5. With 100 samples, the values at scales 1 to 8 are erratic: 2.6, 1.61, 2.89, inf, 1.39, 0.98, inf,
0.41. Set the largest scale below the first scale with an erratic value. At very large scales, a measure with a short
minimum length returns finite but meaningless values such as 0.0 (see [Handle short series, nan and
inf](handle-missing-values.md)).

[Conventions](../reference/conventions.md) lists the parameters that the measures share.
