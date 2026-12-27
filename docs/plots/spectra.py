"""The power spectrum of a sine wave with a little noise and of white noise."""

import matplotlib.pyplot as plt
import numpy as np

import pyentrp as pe

n, fs = 1000, 100
t = np.arange(n) / fs
rng = np.random.default_rng(42)
signals = {
    "Sine wave and a little noise": np.sin(2 * np.pi * 5 * t) + 0.1 * rng.standard_normal(n),
    "White noise": rng.standard_normal(n),
}

_, axes = plt.subplots(1, 2, sharey=True)
for ax, (title, x) in zip(axes, signals.items(), strict=True):
    power = np.abs(np.fft.rfft(x - x.mean())) ** 2
    ax.plot(np.fft.rfftfreq(n, 1 / fs), power / power.sum(), color="C0", linewidth=1)
    ax.set(title=title, xlabel="frequency (Hz)")
    entropy = pe.spectral_entropy(x, fs=fs, normalize=True)
    ax.text(0.97, 0.9, f"normalized spectral entropy {entropy:.2f}", transform=ax.transAxes, ha="right")
axes[0].set_ylabel("share of the power")
