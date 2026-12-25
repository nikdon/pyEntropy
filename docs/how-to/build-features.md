# Use entropy measures as model features

This guide converts recordings into a feature matrix with one row per window and one column per feature. It also covers
three precautions: a split that prevents data leakage, explicit handling of missing values, and an amplitude-only
baseline. [Choose a measure](choose-a-measure.md) covers the choice of measures.

## 1. Split the data, then cut windows

Overlapping windows share samples. If one window is in the training set and an overlapping window is in the test set,
test samples leak into the training data. Split the recordings **before** cutting windows:

- **By subject** (or machine), if the model has to generalize to new subjects. Assign all windows of a subject to the
  same set.
- **By time**, if the model makes forecasts. Train on `signal[:cut]`, test on `signal[cut:]`, and cut windows from each
  part separately. Each window must end at or before the time of its prediction.

Use the same sampling rate, window size and measure parameters for all recordings. Choose a window that is [long enough
for every measure](choose-parameters.md#the-length-of-the-series).

## 2. Compute the features of a window

```{testcode}
import numpy as np
import pyentrp as pe


sampen = pe.Measure(pe.TemplateMatching(m=2), pe.entropy_rate)


def features(window):
    if np.ptp(window) == 0:  # a constant window is a sensor fault
        return np.full(6, np.nan)
    return np.array(
        [
            np.std(window),
            pe.permutation_entropy(window, order=3, normalize=True),
            pe.spectral_entropy(window, normalize=True),
            *pe.multiscale(window, measure=sampen, scales=[1, 2, 3]),
        ]
    )


def feature_matrix(recordings, size=1024, step=512):
    X, y, groups = [], [], []
    for subject, (signal, label) in enumerate(recordings):
        for window in np.lib.stride_tricks.sliding_window_view(signal, size)[::step]:
            X.append(features(window))
            y.append(label)
            groups.append(subject)
    X = np.array(X)
    X[~np.isfinite(X)] = np.nan  # treat inf from sample entropy as missing
    return X, np.array(y), np.array(groups)
```

The columns are the standard deviation, the normalized permutation entropy, the normalized spectral entropy, and the
sample entropy at scales 1 to 3. The standard deviation measures the amplitude and is the baseline in step 5.

## 3. Build the feature matrix

The example simulates 16 subjects. Signals with label 0 are a sine wave with little noise, and signals with label 1
contain more noise. A random gain per subject makes the amplitude independent of the label. The first 1,024 samples of
one recording are set to 0 to simulate a stuck sensor. The first 10 subjects form the training set, and the last 6 form
the test set:

```{testcode}
rng = np.random.default_rng(42)
t = np.arange(4096)
recordings = []
for subject in range(16):
    label = subject % 2
    x = np.sin(2 * np.pi * t / 50) + (0.3, 1.5)[label] * rng.standard_normal(4096)
    recordings.append((rng.uniform(0.5, 2.0) * x / np.std(x), label))
recordings[0][0][:1024] = 0.0

X_train, y_train, groups_train = feature_matrix(recordings[:10])
X_test, y_test, groups_test = feature_matrix(recordings[10:])
print(X_train.shape, X_test.shape)
print(X_train[2].round(2))
```

```{testoutput}
(70, 6) (42, 6)
[1.34 1.   0.41 1.47 1.24 1.16]
```

## 4. Mark the missing values

An entropy of 0 is a valid result: it is the value of a perfectly regular signal. Do not replace missing values by 0. A
window is `nan` if the sensor signal is constant. A scale is `nan` or `inf` if too few templates match (see [Handle
short series, nan and inf](handle-missing-values.md)). If the model requires finite values, add an indicator column for
rows with missing values, and impute the median of the **training** rows. A median over all rows leaks information from
the test set. Models that accept `nan` need no imputation.

```{testcode}
fill = np.nanmedian(X_train, axis=0)


def prepare(X):
    missing = np.isnan(X)
    return np.hstack([np.where(missing, fill, X), missing.any(axis=1, keepdims=True)])


P_train, P_test = prepare(X_train), prepare(X_test)
print(P_train.shape, "rows with missing values:", int(P_train[:, -1].sum()))
```

```{testoutput}
(70, 7) rows with missing values: 1
```

## 5. Compare with an amplitude-only baseline

If a model that uses only the amplitude performs equally well, the entropy features add nothing for this task. The
nearest-centroid classifier below is a placeholder for your model. It assigns each test row to the class with the nearer
mean:

```{testcode}
def nearest_centroid(columns):
    train, test = P_train[:, columns], P_test[:, columns]
    mean, std = train.mean(axis=0), train.std(axis=0)
    z_train, z_test = (train - mean) / std, (test - mean) / std
    centers = np.array([z_train[y_train == k].mean(axis=0) for k in (0, 1)])
    distances = np.linalg.norm(z_test[:, None, :] - centers, axis=2)
    return np.mean(distances.argmin(axis=1) == y_test)


print("amplitude only:", nearest_centroid([0]).round(2))
print("with entropies:", nearest_centroid([0, 1, 2, 3, 4, 5]).round(2))
```

```{testoutput}
amplitude only: 0.67
with entropies: 1.0
```

The gain is random, so the amplitude-only classifier performs at chance level on average. Its accuracy is 0.51 on
average over 20 simulated data sets, and 0.67 for this one. With the entropy features the accuracy is 1.0 for all 20. In
scikit-learn, pass `groups_train` as the `groups` argument of `GroupKFold.split` to keep the windows of each subject in
one fold.
