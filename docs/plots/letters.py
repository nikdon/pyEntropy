"""Ten samples cut into three horizontal bands, each band a class."""

import matplotlib.pyplot as plt
import numpy as np

x = np.array([0, 4, 8, 1, 5, 7, 2, 4, 9, 4])
letters = np.minimum(x // 3, 2)  # 0, 1, 2 for a, b, c

_, ax = plt.subplots()
for low, name in zip((0, 3, 6), "abc", strict=True):
    if low == 3:
        ax.axhspan(low, low + 3, color="#bbbbbb", alpha=0.25, linewidth=0)
    ax.text(10.1, low + 1.5, name, va="center", fontsize=12)
ax.plot(x, color="#bbbbbb", linewidth=1)
for i, letter in enumerate(letters):
    ax.plot(i, x[i], "o", color=f"C{letter}", markersize=9)
    ax.annotate("abc"[letter], (i, x[i]), xytext=(0, 9), textcoords="offset points", ha="center")
ax.set(xlabel="sample", ylabel="value", xticks=range(len(x)), yticks=[0, 3, 6, 9], ylim=(-0.5, 10.5), xlim=(-0.5, 9.5))
