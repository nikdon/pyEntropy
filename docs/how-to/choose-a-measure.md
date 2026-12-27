# Choose a measure

If you have no prior preference, start with three measures. Each one quantifies a different property of the signal:

```python
import pyentrp as pe

pe.sample_entropy(x)  # similarity of segments
pe.permutation_entropy(x, normalize=True)  # rank order of neighboring samples
pe.spectral_entropy(x, normalize=True)  # distribution of power over frequency
```

## By question

| Question | Measure |
|---|---|
| How regular is the signal? | {func}`~pyentrp.sample_entropy` |
| How regular is a signal with fewer than about 200 samples? | {func}`~pyentrp.fuzzy_entropy` |
| Does the temporal order of the samples matter? | {func}`~pyentrp.permutation_entropy`, compared with shuffled copies |
| Is the power concentrated in a few frequencies? | {func}`~pyentrp.spectral_entropy` |
| Does one of these properties change over time? | the same measure on [consecutive windows](build-features.md) |
| Is an irregular signal noise or deterministic chaos? | {func}`~pyentrp.statistical_complexity`, together with the normalized permutation entropy |
| Does the signal have structure on several time scales? | [multiscale analysis](../explanation/multiscale.md) with sample entropy |
| How diverse is a sequence of categories, such as words or states? | {func}`~pyentrp.shannon_entropy` |

## By signal artifact

Recorded signals often contain spikes, drift and changes of gain. The table shows how these artifacts change nine
measures for 1,000 samples of white noise. Bold values differ by more than 10% from the value of the clean signal.

| Measure | Clean | 3 spikes | Drift | Growing gain |
|---|---|---|---|---|
| {func}`~pyentrp.sample_entropy` | 2.20 | **1.55** | **1.27** | **1.85** |
| {func}`~pyentrp.fuzzy_entropy` | 2.15 | **1.52** | **1.08** | 1.94 |
| {func}`~pyentrp.range_entropy` | 1.47 | 1.48 | **0.59** | 1.48 |
| {func}`~pyentrp.cosine_similarity_entropy` | 0.37 | 0.37 | **0.99** | 0.37 |
| {func}`~pyentrp.distribution_entropy` | 0.90 | **0.64** | 0.93 | 0.87 |
| {func}`~pyentrp.permutation_entropy` | 1.00 | 1.00 | 1.00 | 1.00 |
| {func}`~pyentrp.dispersion_entropy` | 1.00 | **0.87** | **0.65** | 0.98 |
| {func}`~pyentrp.lempel_ziv_complexity` | 1.06 | 1.06 | **0.36** | 1.06 |
| {func}`~pyentrp.spectral_entropy` | 0.93 | 0.94 | **0.38** | 0.93 |

The spikes have a height of 30 standard deviations. The drift rises by 10 standard deviations from start to end, and the
gain increases by a factor of five. Each value is the mean over 20 realizations. Permutation, dispersion and spectral
entropy are normalized.

- **Drift** changes seven of the nine measures by more than 10%. Remove it first, for example by subtracting a moving
  average or a fitted line.
- **Spikes** change four of the nine measures. Sample, fuzzy and dispersion entropy depend on the standard deviation,
  which the spikes increase. Distribution entropy depends on the largest distance. Remove the spikes, or use one of the
  other five measures.
- **Permutation entropy** does not change in the table. The drift and the gain change slowly compared with the noise,
  and three spikes affect at most 9 of the 998 windows. A drift of 1,000 standard deviations lowers the value to 0.69.
  The measure depends only on the rank order of neighboring samples, so it ignores the amplitude. If the amplitude is
  relevant, use {func}`~pyentrp.weighted_permutation_entropy` with `order=3`.

## By computation time

Permutation, dispersion and spectral entropy take less than a millisecond for 100,000 samples. Sample entropy takes
about a second and fuzzy entropy about half a minute, because they compare pairs of templates.
[Performance](../reference/performance.md) lists the timings.

## Next steps

- [What entropy measures quantify](../explanation/index.md) relates the twenty measures to each other.
- [Choose the parameters](choose-parameters.md) recommends a starting value for each parameter.
