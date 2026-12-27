"""A sine wave and the same samples in random order."""

import matplotlib.pyplot as plt
import numpy as np

sine = np.sin(2 * np.pi * np.arange(1000) / 50)
shuffled = np.random.default_rng(42).permutation(sine)

_, axes = plt.subplots(1, 2, sharey=True)
for ax, x, title in zip(axes, (sine, shuffled), ("Sine wave", "The same samples, shuffled"), strict=True):
    ax.plot(x[:150], linewidth=1.5)
    ax.set(title=title, xlabel="sample")
axes[0].set_ylabel("value")
