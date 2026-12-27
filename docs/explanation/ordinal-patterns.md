# Ordinal patterns

*Permutation, weighted permutation, amplitude-aware permutation and bubble entropy, and statistical complexity*

Permutation entropy and its weighted forms ask: **how evenly are the rank orders of neighboring samples distributed?**
An **ordinal pattern** is the rank order of the samples in a short embedding vector, called a window: which is the
lowest, which the middle and which the highest. The size of the differences is ignored. The entropy is low if a few
patterns dominate and high if all patterns are equally frequent.

## A worked example

The example uses seven samples and windows of three consecutive samples (`order=3`), which gives five windows.

```{eval-rst}
.. plot:: ordinal_shapes.py
   :alt: Five small line charts, one per window of three samples of the series 4, 7, 9, 10, 6, 11, 3. The first two windows are rising. The third and fifth go up and then down below the start. The fourth goes down and then up above the start.
```

The first two windows have the pattern "low, mid, high", although their steps differ. The third and the fifth have the
pattern "mid, high, low", and the fourth has "mid, low, high". Three of the six possible patterns occur, with counts 2,
2 and 1. Their entropy is 1.52 bits. The maximum, for six equally frequent patterns, is log2(6) = 2.58 bits, so the
normalized entropy is 1.52 / 2.58 = **0.59**:

```{testcode}
import numpy as np
import pyentrp as pe

x = [4, 7, 9, 10, 6, 11, 3]
for i in range(5):
    window = x[i : i + 3]
    print(window, [sorted(window).index(v) for v in window])

print(round(pe.permutation_entropy(x, order=3), 2))
print(round(pe.permutation_entropy(x, order=3, normalize=True), 2))
```

```{testoutput}
[4, 7, 9] [0, 1, 2]
[7, 9, 10] [0, 1, 2]
[9, 10, 6] [1, 2, 0]
[10, 6, 11] [1, 0, 2]
[6, 11, 3] [1, 2, 0]
1.52
0.59
```

The output lists the ranks of the samples in each window, starting at 0 for the lowest. The mathematical term for a rank
order is **permutation**, which gives the measure its name. A window of `order` samples has order! possible patterns,
which is 6 for `order=3`.

## Permutation entropy

{func}`~pyentrp.permutation_entropy` is the basic measure of the family. It is the entropy of the distribution of the
ordinal patterns, as in the example.

- **Use:** the temporal structure of signals whose amplitude is irrelevant or unreliable. A strictly increasing
  transform such as `np.exp(x)` does not change the result. The effect of a spike does not depend on its height.
- **Limitation:** equal values are ranked by position, so a window of equal values counts as rising. A constant series
  and a rising series both give 0. Rounded data contain many equal values, which lowers the entropy. White noise rounded
  to whole numbers has about 7 distinct values and gives 0.94 instead of 1.00. With about 4 distinct values it gives
  0.77.

## Weighted permutation entropy

{func}`~pyentrp.weighted_permutation_entropy` counts each window with a weight proportional to its variance. In the
example the last window has the largest variance (10.9, against 1.6 to 4.7 for the others). The pattern "mid, high, low"
therefore receives 57% of the total weight instead of 40%, and the normalized entropy decreases from 0.59 to 0.55.

- **Use:** signals in which segments of low amplitude should contribute less. An example with `order=3` is a sine wave
  with an amplitude of 1 and 500 samples, followed by 500 samples of noise with a standard deviation of 0.01.
  Permutation entropy gives 0.88, because half of the windows contain only noise. The weighted form gives 0.42, because
  the noise has almost no weight.
- **Limitation:** a few large values dominate the result. An example with `order=3` is 1,000 samples of a sine wave with
  an amplitude of 1 and noise with a standard deviation of 0.1. Three spikes of 30 lower the result from 0.91 to 0.88 on
  average. In one of ten realizations the result is 0.74 or less. Permutation entropy stays at 0.97.
- **Default:** `order` is 2, whereas it is 3 for the other measures that take `order`.

## Amplitude-aware permutation entropy

{func}`~pyentrp.amplitude_aware_permutation_entropy` weights each window by a combination of its mean absolute value and
its mean absolute step. The parameter `amplitude` is the share of the mean absolute value, from 0 to 1. The default is
0.5.

- **Use:** the same signals as for the weighted form, with less sensitivity to spikes. The three spikes described for
  the weighted form change the result by at most 0.03.
- **Limitation:** the result depends on the offset of the signal. A large offset makes all weights nearly equal, and the
  result approaches permutation entropy. In the example of the sine wave followed by noise, an offset of 100 changes the
  result from 0.56 to 0.88. With `amplitude=0` the result is 0.60 with and without the offset. Subtract the mean first,
  or set `amplitude=0`.

## Bubble entropy

{func}`~pyentrp.bubble_entropy` replaces the ordinal pattern by the number of swaps of neighboring samples that bubble
sort needs to sort the window. In the example the five windows of three samples need 0, 0, 2, 1 and 2 swaps. The four
windows of four samples need 0, 3, 2 and 4. The result compares the Rényi entropy of the swap counts for windows of `m +
1` and `m` samples and is 0.53 for `m=3`. The {func}`function page <pyentrp.bubble_entropy>` gives the formula. The
measure has no tolerance and no unit.

- **Use:** longer windows on series of limited length. A window of `m` samples has m! possible patterns but only m(m -
  1)/2 + 1 possible swap counts. For `m=10` the numbers are 3,628,800 and 46.
- **Limitation:** the value has no fixed scale, exceeds 1 for some signals and is not highest for noise. With `m=3`,
  white noise gives about 0.6 and a random walk about 0.8. A sine wave with a period of 50 samples gives 0.12 with
  `m=3`, 0.6 with `m=10` and 2.5 with `m=20`. Compare only values for the same `m`, which has no default for this
  reason.
- **Limitation:** estimates from short series vary strongly. With `m=10` and 50 samples of white noise, the standard
  deviation across realizations is about 0.8, and some values are negative.

## Statistical complexity

{func}`~pyentrp.statistical_complexity` uses the same patterns and asks: **does the signal lie between perfect order and
complete randomness?** It is the product of two factors. One is the normalized permutation entropy, which is near 0 for
an ordered signal. The other is the normalized Jensen-Shannon divergence between the pattern distribution and the
uniform distribution, which is near 0 for white noise. The product is therefore highest in between. The example adds
increasing noise to a sine wave:

```{testcode}
t = np.arange(2000)
for sd in (0, 0.05, 0.2, 1):
    noise = np.random.default_rng(42).normal(0, sd, 2000)
    y = np.sin(2 * np.pi * t / 50) + noise
    h = pe.permutation_entropy(y, order=5, normalize=True)
    c = pe.statistical_complexity(y, order=5)
    print(f"noise {sd:4.2f}  entropy {h:.2f}  complexity {c:.2f}")
```

```{testoutput}
noise 0.00  entropy 0.27  complexity 0.23
noise 0.05  entropy 0.61  complexity 0.29
noise 0.20  entropy 0.96  complexity 0.07
noise 1.00  entropy 1.00  complexity 0.01
```

The entropy increases with the noise, whereas the complexity first increases and then decreases. **Interpret the two
values together**, as a point in the complexity-entropy plane. The gray dots show the logistic map x → r·x·(1 − x) for
many values of r. The map is deterministic, although its output looks random.

```{eval-rst}
.. plot:: complexity.py
   :alt: A scatter plot, for order 5 and 2,000 samples per signal, of normalized permutation entropy on the horizontal axis against statistical complexity on the vertical axis. A ramp sits at the bottom left and white noise at the bottom right. A sine wave, the logistic map and a random walk lie between them and higher up. Gray dots for the logistic map form an arch.
```

The ramp lies at the bottom left, white noise lies at the bottom right, and signals with structure have a higher
complexity.

- **Use:** signals of intermediate entropy, to test for structure. With `order=5`, the logistic map has an entropy of
  0.68 and a complexity of 0.40. A random walk has an entropy of 0.91 and a complexity of 0.13.
- **Limitation:** a complexity near 0 indicates either an ordered or a random signal. The permutation entropy
  distinguishes the two.
- **Limitation:** short series and rounding increase the complexity of noise. For 1,000 samples of white noise the value
  is 0.17 with `order=6` and 0.51 with `order=7`, although the true value is 0. With `order=5` and 2,000 samples,
  rounding white noise to whole numbers raises the value from 0.01 to 0.15.

## Common properties

- **Computation time.** Each measure takes a few milliseconds or less for 100,000 samples.
  [Performance](../reference/performance.md) lists the timings.
- **Parameters.** All measures take `delay`, the distance between the samples of a window. All measures except bubble
  entropy take `order`, the number of samples in a window, which defaults to 3, or to 2 for the weighted form. Bubble
  entropy takes `m` instead.
- **Length of the series.** The series must contain many more samples than there are possible patterns, which is order!.
  Otherwise the entropy of noise is too low and its complexity is too high. **About 10 samples per pattern give 0.99 for
  white noise.** The output below shows the mean normalized permutation entropy over 10 realizations of white noise.

```{testcode}
:hide:

def noise(seed, n):
    return np.random.default_rng(seed).normal(size=n)


def mean_pe(order, n):
    samples = (noise(seed, n) for seed in range(10))
    return np.mean([pe.permutation_entropy(x, order=order, normalize=True) for x in samples])


print("order   n=50   200  1000  5000")
for order in (3, 5, 6, 7):
    row = [mean_pe(order, n) for n in (50, 200, 1000, 5000)]
    print(f"{order:5d}" + "".join(f"{v:7.2f}" for v in row))
```

```{testoutput}
order   n=50   200  1000  5000
    3   0.98   1.00   1.00   1.00
    5   0.75   0.93   0.99   1.00
    6   0.57   0.78   0.93   0.99
    7   0.44   0.62   0.79   0.93
```

- **Amplitude.** Permutation entropy, bubble entropy and statistical complexity ignore the amplitude. The weighted and
  amplitude-aware forms use it only as a weight.
- **Direction.** The three forms of permutation entropy are highest for noise. Bubble entropy and statistical complexity
  are not. The table compares white noise and a sine wave with a period of 50 samples, for 1,000 samples and `order=3`
  (`m=3` for bubble entropy):

| | Permutation | Weighted | Amplitude-aware | Bubble | Complexity |
|---|---|---|---|---|---|
| White noise | 1.00 | 1.00 | 1.00 | 0.6 | 0.00 |
| Sine wave | 0.49 | 0.39 | 0.52 | 0.12 | 0.27 |

[Choose the parameters](../how-to/choose-parameters.md) covers `order` and `delay`.
