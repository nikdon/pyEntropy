"""White noise, and the same series averaged over blocks of five samples."""

import matplotlib.pyplot as plt
import numpy as np

import pyentrp as pe

k = 5
x = np.random.default_rng(42).standard_normal(60)
means = pe.coarse_grain(x, scale=k)

_, ax = plt.subplots()
ax.plot(x, color="#bbbbbb", marker="o", markersize=4, linewidth=1, label="original")
for i, mean in enumerate(means):
    ax.plot(
        [i * k - 0.4, (i + 1) * k - 0.6], [mean, mean], color="C0", label="mean of five samples" if i == 0 else None
    )
ax.set(xlabel="sample", ylabel="value")
ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
