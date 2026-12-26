"""The three signals of the tutorial: a sine wave, the same with noise, and white noise."""

import matplotlib.pyplot as plt
import numpy as np

rng = np.random.default_rng(42)
sine = np.sin(2 * np.pi * np.arange(1000) / 50)
noise = rng.standard_normal(1000)

signals = (
    ("Sine wave", sine, "C0"),
    ("Sine wave and noise", sine + 0.5 * noise, "C1"),
    ("White noise", noise, "C2"),
)
_, axes = plt.subplots(1, 3, sharey=True)
for ax, (title, x, color) in zip(axes, signals, strict=True):
    ax.plot(x[:150], color=color, linewidth=1.5)
    ax.set(title=title, xlabel="sample")
axes[0].set_ylabel("value")
