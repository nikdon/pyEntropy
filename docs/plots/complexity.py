"""Normalized permutation entropy against statistical complexity for five signals and the logistic map."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np

import pyentrp as pe

ORDER = 5
N = 2000


def logistic(r):
    """Return N samples of the logistic map with parameter r."""
    x = np.empty(N)
    v = 0.4
    for i in range(N):
        v = r * v * (1 - v)
        x[i] = v
    return x


# both coordinates come from one distribution of ordinal patterns
functions = {"H": partial(pe.shannon, normalize=True), "C": pe.jensen_shannon_complexity}
plane = pe.Measure(pe.OrdinalPatterns(order=ORDER), functions)


walk = np.cumsum(np.random.default_rng(0).normal(size=N))
signals = {
    "ramp": (np.arange(N), (6, 8)),
    "sine wave": (np.sin(2 * np.pi * np.arange(N) / 50), (6, 8)),
    "logistic map, r = 4": (logistic(4.0), (6, -14)),
    "random walk": (walk, (6, 8)),
    "white noise": (np.random.default_rng(0).normal(size=N), (-60, 12)),
}

_, ax = plt.subplots()
sweep = [plane(logistic(r)) for r in np.linspace(3.55, 4.0, 60)]
ax.plot(
    [p["H"] for p in sweep],
    [p["C"] for p in sweep],
    "o",
    color="#bbbbbb",
    markersize=4,
    label="logistic map, r from 3.55 to 4",
)
for name, (x, offset) in signals.items():
    h, c = plane(x).values()
    ax.plot(h, c, "o", color="C0", markersize=8)
    ax.annotate(name, (h, c), xytext=offset, textcoords="offset points", fontsize=9)
ax.set(xlabel="normalized permutation entropy", ylabel="statistical complexity", xlim=(-0.03, 1.05), ylim=(-0.02, 0.52))
ax.legend(loc="upper left")
