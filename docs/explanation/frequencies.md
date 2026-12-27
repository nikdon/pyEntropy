# Frequencies and components

*Spectral, SVD and wavelet entropy*

The measures in this family ask: **is the signal concentrated in a few components, or spread evenly over many?** The
components are frequencies in spectral entropy, time scales in wavelet entropy, and vectors estimated from the data in
SVD entropy. Their strength is the power, the energy and the singular value, respectively. The entropy is low if one
component dominates, and high if all components are equally strong.

## Principle

The power of a sine wave is concentrated at one frequency. White noise has the same expected power at every frequency.
The power at each frequency, divided by the total power, is a share between 0 and 1, and all shares sum to 1. The
entropy of these shares is the **spectral entropy**.

```{eval-rst}
.. plot:: spectra.py
   :alt: Two power spectra. For a sine wave with a little noise, a high peak at 5 Hz stands above a low background. For white noise, the power is spread evenly over all frequencies. The normalized spectral entropy is 0.03 for the sine wave and 0.93 for the noise.
```

```{testcode}
import numpy as np
import pyentrp as pe

rng = np.random.default_rng(42)
t = np.arange(1000) / 100
sine = np.sin(2 * np.pi * 5 * t) + 0.1 * rng.standard_normal(1000)
noise = rng.standard_normal(1000)

for name, x in [("sine", sine), ("noise", noise)]:
    print(f"{name:5s} {pe.spectral_entropy(x, fs=100, normalize=True):.2f}")
```

```{testoutput}
sine  0.03
noise 0.93
```

`normalize=True` divides the entropy by its maximum, so the result lies between 0 and 1.

## Spectral entropy

{func}`~pyentrp.spectral_entropy` is the basic measure of the family. It is the entropy of the power spectrum of the
whole series. The mean is subtracted first, so an offset has no effect.

- **Use:** oscillating signals such as EEG or vibration, to quantify how strongly the power is concentrated. An example
  is a 5 Hz sine wave with noise. For noise of 0.1, 0.5 and 1.0 times the amplitude of the sine wave, the normalized
  entropy is about 0.03, 0.41 and 0.72.
- **Limitation:** white noise gives 0.93, not 1. The estimated spectrum of a single realization fluctuates around its
  expected value, which lowers the entropy. The value also depends on the length: it is about 0.89 with 100 samples and
  0.95 with 16,000. Compare series of the same length.

**`method`.** The periodogram estimates the spectrum from one Fourier transform of the whole series. Welch's method
divides the series into half-overlapping segments of `nperseg` samples (256 by default) and averages their spectra.
Averaging reduces the fluctuations: white noise gives 0.98 instead of 0.93. Shorter segments also resolve fewer
frequencies, so narrow peaks become wider: a sine wave with noise gives 0.56 instead of 0.41. Use the periodogram for
narrow peaks. Use Welch's method for smooth spectra if the series is several times longer than `nperseg`. Values from
the two methods are not comparable.

**`fs` and `band`.** `fs` is the sampling frequency. It does not affect the entropy and only defines the unit of `band`.
`band=(low, high)` restricts the analysis to the frequencies in this range. An example is 2,000 samples of a 10 Hz sine
wave at a sampling frequency of 250 Hz. Its amplitude is 1, and the noise has a standard deviation of 0.5. The power
line adds a 50 Hz interference with an amplitude of 3. With `band=(1, 40)` the result is 0.19 with and without the
interference. Without `band`, the interference lowers the result from 0.40 to 0.12. `normalize=True` divides by the
logarithm of the number of frequencies in the band, so compare values only for the same `band`.

## SVD entropy

{func}`~pyentrp.svd_entropy` estimates the components from the data. It arranges all embedding vectors, or windows, of
`m` samples as the rows of a matrix. The singular value decomposition (SVD) of this matrix gives `m` orthogonal
**components** and their singular values. SVD entropy is the entropy of the normalized singular values.

A sine wave has two components for any `m` above 1, because its windows lie in a plane. The singular values of white
noise are nearly equal, so its entropy is close to log2(`m`): 1.58, 2.32 and 3.32 bits for `m` 3, 5 and 10. A
sine wave with a period of 50 samples gives 0.45, 0.61 and 0.84 bits. Two equal components would give 1 bit, but one of
its components is much stronger than the other.

- **Use:** signals with a few oscillations of unknown frequency. Choose an `m` larger than the expected number of
  components. A sum of two sine waves has four components, so `m=3` is too small.
- **Limitation:** the value depends on `m` and `delay`, also with `normalize=True`. Use the same values for all
  recordings of a comparison. With `delay=1` the samples in a window of a slow signal are nearly equal, so one component
  dominates. A sine wave with a period of 50 samples gives 0.28 (normalized) with `delay=1` and 0.63 with `delay=10`.
- **Limitation:** the mean is not subtracted, and an offset acts as one dominant component. White noise with an offset
  of 100 gives 0.06 instead of 1.00, whereas its spectral entropy stays at 0.93. Subtract the mean first.

## Wavelet entropy

{func}`~pyentrp.wavelet_entropy` divides the signal into time scales. A wavelet transform separates the signal into
levels. Level 1 contains the upper half of the frequency range, level 2 contains the next quarter, and so on. Wavelet
entropy is the entropy of the shares of the energy in the levels.

- **Use:** short signals, such as EEG segments, to quantify how the energy is distributed over the time scales.
- **Limitation:** the maximum does not correspond to white noise, which has half of its energy in level 1, a quarter in
  level 2, and so on. The maximum corresponds to equal energy in all levels, as in 1/f noise, whose power is inversely
  proportional to the frequency. With 1,024 samples, the normalized wavelet entropy is 0.69 for white noise and 0.99 for
  1/f noise. Spectral entropy gives the opposite order, 0.93 and 0.76.
- **Limitation:** the default number of levels increases with the length of the series, and so does the value. White
  noise gives 1.33 bits with 64 samples and 1.94 bits with 1,024. Set `levels` explicitly if the lengths differ. With
  `levels=4`, white noise gives about 1.6 bits from 256 samples on.

## Common properties

**The three measures depend on the strength of the components and hardly on the phases.** A surrogate series with random
phases has the same power at every frequency as the original, but a different time course. The logistic map is a
suitable test case. Each sample is a fixed function of the preceding one, so the series is deterministic, although its
spectrum is nearly flat:

```{testcode}
x = np.empty(1000)
x[0] = 0.3
for i in range(1, 1000):
    x[i] = 4 * x[i - 1] * (1 - x[i - 1])

# same power at every frequency, random phases
spectrum = np.fft.rfft(x)
phases = np.exp(2j * np.pi * np.random.default_rng(1).random(len(spectrum)))
phases[[0, -1]] = 1
copy = np.fft.irfft(np.abs(spectrum) * phases, n=1000)

measures = {
    "spectral entropy": lambda y: pe.spectral_entropy(y, normalize=True),
    "SVD entropy": lambda y: pe.svd_entropy(y, normalize=True),
    "wavelet entropy": lambda y: pe.wavelet_entropy(y, normalize=True),
    "permutation entropy": lambda y: pe.permutation_entropy(y, order=3, normalize=True),
    "sample entropy": lambda y: pe.sample_entropy(y, m=2),
}
for name, f in measures.items():
    print(f"{name:19s} logistic map {f(x):.2f}   random phases {f(copy):.2f}")
```

```{testoutput}
spectral entropy    logistic map 0.93   random phases 0.93
SVD entropy         logistic map 0.90   random phases 0.90
wavelet entropy     logistic map 0.63   random phases 0.62
permutation entropy logistic map 0.83   random phases 1.00
sample entropy      logistic map 0.64   random phases 2.26
```

Spectral, SVD and wavelet entropy do not distinguish the logistic map from its surrogate. Permutation and sample entropy
do, because they compare consecutive samples. The logistic map also has the same spectral entropy as white noise, 0.93.
A high spectral entropy therefore shows that the power is spread over many frequencies. It does not show that the signal
is random.

Use the measures of this family for questions about oscillations, and those of the [other three
families](index.md#four-families-of-measures) for questions about the temporal order. The measures of this family need
no tolerance and no symbols, and they are fast. A slow drift changes all three, so remove trends first.
