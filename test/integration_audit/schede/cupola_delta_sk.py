#!/usr/bin/env python3
"""Cupola e Q* contro delta a P = 0.10, ciclo Matsubara con Sigma(k).  Valori dagli ultimi log; delta 1e-7 non fermo e su griglia estesa."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRID, SURF, BLU = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb", "#2a78d6"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "lines.linewidth": 2})
d = np.array([3e-3, 1e-3, 3e-4, 1e-4, 1e-6, 1e-7])
c = np.array([0.6, 6.2, 31.4, 57.8, 108.6, 116.9])
x = np.array([1.0000, 1.0026, 1.0096, 1.0130, 1.0195, 1.0252])
D = np.array([0.0040, 0.0057, 0.0084, 0.0108, 0.0151, 0.0166])
fig, ax = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
for a, y, t, yl in ((ax[0], c, "Altezza della cupola", "cupola (1e-5)"), (ax[1], x, "Posizione del massimo", "Q*/Q_FF"), (ax[2], D, "Spessore delle linee", "D")):
    a.plot(d[:-1], y[:-1], color=BLU, marker="o", ms=7)
    a.plot(d[-2:], y[-2:], color=BLU, ls=(0, (3, 3)))
    a.plot(d[-1], y[-1], ls="none", marker="o", ms=7, mfc=SURF, mec=BLU, mew=2)
    a.set(xscale="log", title=t, xlabel="δ  (verso criticità →)", ylabel=yl)
    a.invert_xaxis()
ax[1].axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
sec = ax[0].secondary_xaxis("top", functions=(lambda v: 4 * np.pi * v, lambda v: v / (4 * np.pi)))
sec.set_xlabel("4π δ: distanza minima dalla linea in g")
fig.suptitle("P = 0.10, stati del ciclo Matsubara.  Cerchio vuoto: non ancora fermo, griglia diversa", color=INK)
fig.savefig("out/report_20261103/cupola_delta_sk.png", dpi=125)
