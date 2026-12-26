# Symbol sequences

*Dispersion, reverse dispersion, slope and corrected conditional entropy, and Lempel-Ziv complexity*

The measures in this family first replace each sample by a **symbol** from a small set. They then ask: **how repetitive
is the sequence of symbols?** The entropy is low if a few patterns of consecutive symbols dominate, and high if all
patterns are equally frequent.

## A worked example

The example divides the range of the signal into three horizontal bands, called classes a, b and c (`classes=3`). Each
sample is replaced by the symbol of its class.

```{eval-rst}
.. plot:: letters.py
   :alt: A line chart of the ten samples 0, 4, 8, 1, 5, 7, 2, 4, 9, 4 in three horizontal bands. The lowest band, from 0 to 3, is class a, the middle band is class b and the top band, from 6 to 9, is class c. The symbols are a b c a b c a b c b.
```

The ten samples give the sequence `abcabcabcb`. An embedding vector, or window, of two consecutive symbols (`m=2`) is a
**dispersion pattern**. The nine windows are `ab`, `bc`, `ca`, `ab`, `bc`, `ca`, `ab`, `bc` and `cb`. Three classes
allow 9 possible patterns. Four of them occur, with counts 3, 3, 2 and 1. Their entropy is 1.89 bits. The maximum is
log2(9) = 3.17 bits, so the normalized entropy is **0.60**:

```{testcode}
from collections import Counter

import numpy as np
import pyentrp as pe

x = [0, 4, 8, 1, 5, 7, 2, 4, 9, 4]
symbols = "".join("abc"[min(v // 3, 2)] for v in x)
patterns = [symbols[i : i + 2] for i in range(len(symbols) - 1)]
counts = Counter(patterns)
print(symbols, dict(counts))

p = np.array(list(counts.values())) / len(patterns)
print(round(-np.sum(p * np.log2(p)), 2))
de = pe.dispersion_entropy(x, classes=3, m=2, mapping=pe.DispersionMapping.LINEAR)
print(round(de, 2))
```

```{testoutput}
abcabcabcb {'ab': 3, 'bc': 3, 'ca': 2, 'cb': 1}
1.89
1.89
```

The example uses bands of equal width between the smallest and the largest value (`mapping=pe.DispersionMapping.LINEAR`). A value on a
boundary belongs to the higher class, and the largest value belongs to the highest class. The default, `DispersionMapping.NCDF`,
places the boundaries at the quantiles of a normal distribution with the mean and the standard deviation of the series.
The classes of a normally distributed signal are then about equally frequent, and outliers have less influence on the
boundaries.

## Dispersion entropy

{func}`~pyentrp.dispersion_entropy` is the entropy of the dispersion patterns, as in the example. `classes` is the
number of symbols, and `m` is the length of a pattern.

- **Use:** the irregularity of series with at least a few hundred samples. The patterns retain information about the
  amplitude, which permutation entropy ignores.
- **Limitation:** the measure needs about 10 samples per possible pattern. There are `classes ** m` patterns: 27 by
  default and 216 with 6 classes. With 3 classes, white noise gives a normalized entropy of 0.99 for 270 samples. With 6
  classes it gives 0.89 for 200 samples and 0.99 for about 2,000.
- **Limitation:** outliers lower the result. Three spikes of 30 in 1,000 samples of white noise lower the default
  normalized result from 1.00 to 0.87. With `DispersionMapping.LINEAR` the spikes widen the bands, nearly all other samples fall
  into one class, and the result is 0.02. Without spikes, `LINEAR` gives 0.72 for normally distributed noise, whose
  extreme values are rare, and 1.00 for uniformly distributed noise.

## Reverse dispersion entropy

{func}`~pyentrp.reverse_dispersion_entropy` measures how far the distribution of the dispersion patterns is from
uniform. It is the sum of the squared differences between each relative frequency and 1 / K, where K is the number of
possible patterns. The four patterns in the example have relative frequencies of 3/9, 3/9, 2/9 and 1/9. Their squares
sum to 23/81. The sum of the squared differences equals the sum of the squares minus 1 / K, so the result is 23/81 - 1/9
= 0.17.

- **Use:** a measure that is near 0 for white noise and increases with regularity. With `normalize=True`, a signal with
  a single pattern gives 1.
- **Limitation:** outliers raise the result. With `DispersionMapping.LINEAR` and three spikes, white noise gives 0.95, or 0.98
  with `normalize=True`. A high value normally indicates a regular signal, the opposite of dispersion entropy.

## Slope entropy

{func}`~pyentrp.slope_entropy` derives the symbols from the differences between neighboring samples. Its five symbols
are a large decrease, a small decrease, no change, a small increase and a large increase. A difference of at most
`delta` counts as no change, and a difference above `gamma` counts as large. Both thresholds have the unit of the
signal. A window of `m` samples gives a pattern of `m - 1` symbols.

The differences in the example are 4, 4, -7, 4, 2, -5, 2, 5 and -5. With `m=3`, `gamma=3` and `delta=0.5` they form 8
patterns of two symbols. One pattern occurs twice, so the entropy is 2.75 bits.

- **Use:** signals in which both the direction and the size of the changes matter. Unlike permutation entropy, the
  measure distinguishes constant from rising segments. With the default parameters, white noise with a standard
  deviation of 1 gives 3.8 bits. A sine wave with an amplitude of 1 and a period of 50 samples gives 1.5 bits. The
  maximum is 4.6 bits.
- **Definition:** the original algorithm divides the pattern counts by the number of distinct patterns, not by the
  number of windows. Its result is not an entropy and depends on the length of the series: 1,000 samples of white noise
  give about -119. Pass `frequency=pe.SlopeFrequency.PATTERNS` to reproduce published values.
- **Limitation:** `gamma` and `delta` depend on the unit of the signal. An example is a sine wave with an amplitude of
  1, a period of 50 samples and noise with a standard deviation of 0.2. Multiplying the signal by 10 changes the result
  from 2.0 to 3.6 bits. Scale the signal first, or derive the thresholds from its differences.

## Corrected conditional entropy

{func}`~pyentrp.corrected_conditional_entropy` asks: **how well do the preceding symbols predict the next one?** The
symbols are `levels` bands of equal width, 6 by default. For each pattern length L, the measure computes the entropy of
the last symbol given the L - 1 symbols before it. The result is the minimum over L.

The uncorrected conditional entropy is biased. As L increases, most patterns occur only once, and their last symbol
appears perfectly predictable because no second observation exists. **The correction** adds the share of windows whose
pattern occurs only once, multiplied by the entropy of single symbols. The table shows the values for 200 samples of
white noise. Its last line is the result of the function:

```{testcode}
:hide:

def entropy(patterns):
    c = np.array(list(Counter(patterns).values()))
    return -np.sum(c / c.sum() * np.log(c / c.sum()))


y = np.random.default_rng(42).normal(size=200)
levels = np.minimum(np.floor(6 * (y - y.min()) / np.ptp(y)).astype(int), 5)
e1, before = entropy(levels), 0.0
print("L   conditional   share seen only once   corrected")
for length in range(1, 8):
    patterns = [tuple(levels[i : i + length]) for i in range(len(levels) - length + 1)]
    e = entropy(patterns)
    once = np.mean([c == 1 for c in map(Counter(patterns).get, patterns)])
    cond = e - before
    print(f"{length}   {cond:11.2f}   {once:20.2f}   {cond + once * e1:9.2f}")
    before = e
print(round(pe.corrected_conditional_entropy(y), 2))
```

```{testoutput}
L   conditional   share seen only once   corrected
1          1.48                   0.00        1.48
2          1.42                   0.05        1.49
3          1.21                   0.18        1.48
4          0.75                   0.50        1.48
5          0.29                   0.84        1.53
6          0.10                   0.97        1.54
7          0.02                   1.00        1.50
1.48
```

The conditional entropy of white noise decreases to 0, although white noise is not predictable. The corrected value
stays at about 1.5 nats, the entropy of single symbols. The result is in nats. `normalize=True` divides it by the
entropy of single symbols.

- **Use:** short series. For white noise the normalized value lies between 0.94 and 0.97 for lengths from 30 to 5,000
  samples. A sine wave gives 0.01.
- **Limitation:** outliers widen the bands, as with `DispersionMapping.LINEAR` in dispersion entropy. Three spikes of 30 in
  1,000 samples of white noise lower the result from 1.4 to 0.06 nats.

## Lempel-Ziv complexity

{func}`~pyentrp.lempel_ziv_complexity` uses two symbols: 1 for a sample above the median and 0 for all others
(`Symbolization.MEDIAN`, the default). It divides the sequence into **phrases**. Each phrase is the shortest segment that has not
occurred before. A regular sequence repeats earlier segments and has few phrases.

The example gives the sequence `0010110010`. Its four phrases are `0`, `01`, `011` and `0010`, where the end of the
series cuts off the last one. A random binary sequence of n samples has about n / log2(n) phrases. The default divides
by this number, which gives 1.33 for the example.

- **Use:** long series, and analyses in which only the position relative to the median matters. A strictly increasing
  transform does not change the result, and large spikes have little effect.
- **Limitation:** the normalized value exceeds 1 for short random series. White noise gives on average 1.34 with 30
  samples, 1.27 with 50 and 1.06 with 1,000. Dispersion and slope entropy have the opposite bias and are too low for
  short series.
- **Limitation:** each sample contributes only one bit, so the measure uses less amplitude information than the other
  four.

## Common properties

- **Computation time.** Dispersion, reverse dispersion and slope entropy take a few milliseconds or less for 100,000
  samples. The other two take about 0.1 s. [Performance](../reference/performance.md) lists the timings.
- **Symbols.** Dispersion and reverse dispersion entropy use quantile bands of a normal distribution or bands of equal
  width. Corrected conditional entropy uses bands of equal width. Slope entropy uses classes of differences, and
  Lempel-Ziv complexity uses the side of the median. Only slope entropy uses thresholds that do not depend on the
  series.
- **Length of the series.** Dispersion, reverse dispersion and slope entropy need about 10 samples per possible pattern.
- **Offset and scale.** An offset changes none of the measures. A change of scale affects only slope entropy.
- **Direction.** All measures except reverse dispersion entropy are higher for irregular signals. The table compares
  white noise and a sine wave with a period of 50 samples, for 1,000 samples and `normalize=True` where available:

| | Dispersion (0-1) | Reverse (0-1) | Slope (bits) | Corrected conditional (0-1) | Lempel-Ziv |
|---|---|---|---|---|---|
| White noise | 1.00 | 0.00 | 3.8 | 0.97 | 1.06 |
| Sine wave | 0.49 | 0.25 | 1.5 | 0.01 | 0.11 |

[Choose the parameters](../how-to/choose-parameters.md) covers `classes`, `m` and `levels`.
