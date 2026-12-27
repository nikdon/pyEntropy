# Migrate from 2.x

Version 3 has a new API in the package `pyentrp`. There are two paths:

1. [Change nothing now](#change-nothing-now). `from pyentrp import entropy` keeps the 2.x API.
2. [Move to version 3 calls](#move-to-version-3-calls).

Both need Python 3.11 or later and NumPy 1.26 or later.

## Change nothing now

```python
from pyentrp import entropy as ent
```

This module keeps the names, signatures, defaults and results of 2.3.0. Every function warns with
`DeprecationWarning`, and the message names its replacement. Python shows this warning by default only for code that is
run directly, such as a script. To find all calls, run the program with `python -W error::DeprecationWarning`.

Some results differ, mostly for degenerate input for which 2.x gave no meaningful result:

- NaN, `NaT` or infinity raises `ValueError` in `util_granulate_time_series`, `multiscale_entropy`,
  `composite_multiscale_entropy` and the permutation entropies. `NaT` also does so in `fuzzy_entropy` and
  `dispersion_entropy`.
- `permutation_entropy`, `multiscale_permutation_entropy` and `weighted_permutation_entropy` raise `ValueError` for an
  order or delay below 1, a series without a complete window (2.x returned -0.0 or 0.0) and an order above 20. Order 1
  with `normalize=True` gives 0.0 (2.x raised `ZeroDivisionError`).
- `weighted_permutation_entropy` compares and subtracts large integers exactly. Its weights, the default tolerance of `fuzzy_entropy` and the
  mapping of `dispersion_entropy` no longer overflow or underflow for extreme amplitudes (2.x returned 0.0 or NaN).
- `shannon_entropy` raises `ValueError` for an empty series (2.x returned -0.0) and `TypeError` for a set or another
  object that is not a sequence. It counts all values of a multidimensional array and the characters of bytes.
- `time_delay_embedding` and `util_pattern_space` raise `ValueError` for a dimension or delay below 1.
- `sample_entropy` raises `ValueError` for a series that is not one-dimensional. `util_granulate_time_series` does the
  same, except that it accepts a column.
- `permutation_entropy` and `multiscale_permutation_entropy` take numbers only. 2.x also ordered strings.
- Complex input raises `TypeError` in the permutation, dispersion and fuzzy entropies.
- `util_pattern_space` drops the imaginary part of a list of complex numbers, for which 2.x raised `TypeError`.
- `weighted_permutation_entropy`, `dispersion_entropy` and `fuzzy_entropy` subtract large integers exactly, so their
  results differ from 2.x for integers above 2**53.
- `shannon_entropy` does not convert a list to one type. 2.x counted 1 and `"1"` as one symbol. In a list that holds a
  string, 2.x counted 1 and 1.0 as two symbols.

## Move to version 3 calls

```python
import pyentrp as pe
```

Every parameter except the series is passed by keyword. In the table, `x` is the series and `r` is the tolerance. 2.x
used `r = 0.1 * np.std(x)` for sample entropy and its multiscale variants.

| 2.x | 3.0 |
|---|---|
| `sample_entropy(x, L, r)[-1]` | `pe.sample_entropy(x, m=L - 1, tolerance=r)` |
| `multiscale_entropy(x, L, r, maxscale=S)` | `pe.multiscale(x, measure=pe.Measure(pe.TemplateMatching(m=L - 1, tolerance=r), pe.entropy_rate), scales=range(1, S + 1))` |
| `composite_multiscale_entropy(x, L, S, r)` | `pe.composite_multiscale(x, measure=pe.Measure(pe.TemplateMatching(m=L - 1, tolerance=r), pe.entropy_rate), scales=range(1, S + 1))` |
| `rcmse(x, L, S, r)` | `pe.refined_composite_multiscale(x, measure=pe.Measure(pe.TemplateMatching(m=L - 1, tolerance=r), pe.entropy_rate), scales=range(1, S + 1))` |
| `permutation_entropy(x, order, delay, normalize)` | `pe.permutation_entropy(x, order=order, delay=delay, normalize=normalize)` |
| `multiscale_permutation_entropy(x, m, delay, S)` | `pe.multiscale(x, measure=pe.Measure(pe.OrdinalPatterns(order=m, delay=delay), pe.shannon), scales=range(1, S + 1))` |
| `weighted_permutation_entropy(x, order, delay, normalize)` | `pe.weighted_permutation_entropy(x, order=order, delay=delay, normalize=normalize)` |
| `fuzzy_entropy(x, L, r, n)` | `pe.fuzzy_entropy(x, m=L, tolerance=r, exponent=n)` |
| `dispersion_entropy(x, classes, order, delay, mapping, normalize)` | `pe.dispersion_entropy(x, classes=classes, m=order, delay=delay, mapping=pe.DispersionMapping(mapping), normalize=normalize)` |
| `shannon_entropy(x)` | `pe.shannon_entropy(x)` |
| `time_delay_embedding(x, d, delay)` | `pe.time_delay_embedding(x, m=d, delay=delay)` |
| `util_pattern_space(x, lag, dim)` | `pe.time_delay_embedding(x, m=dim, delay=lag).astype(float)` |
| `util_granulate_time_series(x, scale)` | `pe.coarse_grain(x, scale=scale)` |

`util_pattern_space` requires `len(x) >= lag * dim`, as in 2.x. `pe.time_delay_embedding` requires only one window,
`(m - 1) * delay + 1` samples, and so accepts shorter series.

The `sample_length` L of 2.x equals `m + 1` for sample entropy, so L = 3 becomes `m=2`. Fuzzy entropy is the
exception: its `sample_length` was already `m`. `time_delay_embedding` returns a read-only view, and `.astype(float)`
or `.copy()` makes it writable. The default `maxscale` of 2.x was `len(x)`.

```{testcode}
import numpy as np
import pyentrp as pe

x = np.random.default_rng(42).standard_normal(1000)
r = 0.1 * np.std(x)  # the default of 2.x
measure = pe.Measure(pe.TemplateMatching(m=2, tolerance=r), pe.entropy_rate)
print(round(pe.sample_entropy(x, m=2, tolerance=r), 3))
print(pe.multiscale(x, measure=measure, scales=range(1, 4)).round(3))
```

```{testoutput}
2.949
[2.949 2.791 2.119]
```

### Changed behavior

With the same explicit tolerance, the results of 2.x and the new API agree within rounding error. The following cases
differ:

- **Default tolerance.** The default is `0.2 * std(x)` for every measure whose tolerance has the unit of the signal. In
  2.x, sample entropy, its multiscale variants and `rcmse` used `0.1 * std(x)`. Pass `tolerance=0.1 * np.std(x)` to
  reproduce 2.x results. For a constant series, 2.x used a tolerance of 0 and returned inf or NaN, whereas 3.0 returns
  0. A tolerance of 0 raises `ValueError`.
- **Return value.** `sample_entropy` returns SampEn(m, r) as a float. In 2.x it returned an array whose last entry was
  this value. The other entries were computed from the first samples of the same templates, so they differ slightly from
  a call with a smaller `m`.
- **Scales.** Pass `scales=` with the scales to evaluate, in output order, such as `range(1, 6)` or `[1, 2, 4, 8]`.
  Scales that are too short return NaN with one `RuntimeWarning`.
- **Coarse-graining precision.** The new API computes block means in float64. The 2.x functions that coarse-grain
  float32 input in float32 retain that behavior in `pyentrp.entropy`. Rounding a block mean can change ties and
  template matches.
- **inf instead of NaN.** If templates of m samples match but no templates of m + 1 samples do, `rcmse` returned NaN.
  `refined_composite_multiscale` returns inf, as `sample_entropy` does. The value is still NaN if no templates match at
  either length. `~np.isfinite(values)` selects both cases.
- **Masked values, `NaT` and text.** The new API raises an error for a masked value. Its measures of numbers also
  raise one for `NaT` and text. 2.x used the value under a mask in most functions, turned `NaT` into a number in
  some and converted text such as `"4"`.
- **Errors.** A series with NaN or infinity and one that is not one-dimensional raise an error. The exception is
  `shannon_entropy`, which accepts NaN and infinity and counts them as values. A single measure also raises an error for
  a series that is empty or too short. A multiscale function instead returns NaN with a warning. See
  [Handle short series, nan and inf](handle-missing-values.md). For a batch of series, pass the time axis to a measure
  or multiscale function, as in `measure(batch, axis=-1)`.

The new API also has things that 2.x did not have. [Composition](../explanation/composition.md) explains them.
