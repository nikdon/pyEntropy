# Performance

The timings were measured on 2026-12-25 with pyentrp 3.0.0.dev0 (commit 7cf4f73), Python 3.13.18 and NumPy 2.2.6 on an
Apple M4 Pro. The input is white noise. Each value is the best of up to 3 `timeit` repeats, and calls longer than 2 s
were timed once. Each benchmark ran in its own process, on one thread. Sample, approximate and fuzzy entropy use a
tolerance of 0.2 standard deviations. Range and cosine similarity entropy use their default tolerances. N is the length
of one series.

| Function | N = 1,000 | N = 10,000 | N = 100,000 |
|---|---|---|---|
| `shannon_entropy (10 quantile bins)` | 9 µs | 40 µs | 322 µs |
| `permutation_entropy (order 3)` | 14 µs | 40 µs | 275 µs |
| `permutation_entropy (order 6)` | 30 µs | 88 µs | 654 µs |
| `weighted_permutation_entropy (order 3)` | 30 µs | 86 µs | 588 µs |
| `multiscale permutation_entropy (order 3, scale 5)` | 90 µs | 212 µs | 1.4 ms |
| `dispersion_entropy (6 classes, m 3)` | 34 µs | 96 µs | 622 µs |
| `composite_multiscale permutation_entropy (order 3, scale 5)` | 245 µs | 572 µs | 3.6 ms |
| `refined_composite_multiscale dispersion_entropy (6 classes, m 3, scale 5)` | 391 µs | 854 µs | 5.2 ms |
| `sample_entropy (m=2)` | 467 µs | 15.4 ms | 1.4 s |
| `multiscale sample_entropy (m=2, scale 5)` | 1.0 ms | 31.3 ms | 2.4 s |
| `composite_multiscale sample_entropy (m=2, scale 5)` | 2.1 ms | 66.6 ms | 4.6 s |
| `refined_composite_multiscale sample_entropy (m=2, scale 5)` | 2.1 ms | 64.3 ms | 4.5 s |
| `fuzzy_entropy (m=2)` | 4.1 ms | 340.9 ms | 29.7 s |
| `approximate_entropy (m=2)` | 1.0 ms | 28.7 ms | 2.3 s |
| `range_entropy (m=2, r=0.2)` | 2.7 ms | 224.4 ms | 18.7 s |
| `cosine_similarity_entropy (m=2)` | 838 µs | 63.4 ms | 4.3 s |
| `distribution_entropy (m=2, 512 bins)` | 4.5 ms | 275.2 ms | 24.4 s |
| `bubble_entropy (m=10)` | 72 µs | 420 µs | 3.5 ms |
| `amplitude_aware_permutation_entropy (order 3)` | 30 µs | 99 µs | 721 µs |
| `statistical_complexity (order 4)` | 19 µs | 50 µs | 347 µs |
| `reverse_dispersion_entropy (6 classes, m 3)` | 33 µs | 95 µs | 623 µs |
| `slope_entropy (m=3)` | 23 µs | 101 µs | 1.2 ms |
| `lempel_ziv_complexity (median)` | 506 µs | 5.5 ms | 78.6 ms |
| `corrected_conditional_entropy (6 levels)` | 498 µs | 8.3 ms | 131.7 ms |
| `spectral_entropy (welch)` | 45 µs | 143 µs | 1.1 ms |
| `svd_entropy (m 3)` | 44 µs | 126 µs | 835 µs |
| `wavelet_entropy (db4)` | 164 µs | 492 µs | 3.2 ms |
| `4 functions of one ordinal statistic (order 4)` | 27 µs | 59 µs | 354 µs |
| `4 separate ordinal measures (order 4)` | 75 µs | 202 µs | 1.4 ms |
| `composed permutation_entropy (order 3)` | 15 µs | 40 µs | 273 µs |
| `composed sample_entropy (m=2)` | 468 µs | 15.4 ms | 1.4 s |
| `refined_composite_multiscale user statistic, pool=sum (scale 8)` | 82 µs | 167 µs | 927 µs |
| `refined_composite_multiscale permutation_entropy, pool=pooled_counts (order 3, scale 5)` | 289 µs | 620 µs | 3.6 ms |
| `permutation_entropy (order 9)` | 56 µs | 276 µs | 3.2 ms |
| `permutation_entropy, batch of 32 series (order 3)` | 461 µs | 1.3 ms | 9.0 ms |
| `composite_multiscale permutation_entropy, diagnostics (order 3, scale 5)` | 256 µs | 584 µs | 3.6 ms |

Some rows belong together:

- `4 functions of one ordinal statistic` is one `Measure` with a dict of four functions, so the patterns are counted
  once. `4 separate ordinal measures` returns the same numbers and counts them four times.
- A `composed` row is a `Measure` that gives the same result as the named function of the same name.
- `user statistic, pool=sum` uses a function written for the benchmark as the statistic. It counts rising and other
  steps.
- `batch of 32 series` is one call with `axis=-1` on 32 series of length N each.
- `diagnostics` returns a `MultiscaleResult`. It does the same work as the `composite_multiscale permutation_entropy`
  row and also keeps the statistics.

To reproduce the timings, run `python -m benchmarks.bench --sizes 1000 10000 100000` with `OMP_NUM_THREADS=1` and, on
macOS, `VECLIB_MAXIMUM_THREADS=1`.
