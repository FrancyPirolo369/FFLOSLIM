"""Altezza e posizione della cupola contro la larghezza delle linee in unita' di Q_FF (modello_collasso.py).
Lanciare con: python3 test/integration_audit/schede/collasso.py"""
import numpy as np
import matplotlib.pyplot as plt

import comune  # noqa: F401  (porta nella radice di SLIM)

OUT = "out/report_20261103/ring_cap/collasso"
TAB = {"0.10": (105, 1.021), "0.20": (63, 1.034), "0.30": (20, 1.043), "0.40": (4.5, 1.034)}   # massimo nella tabella
COL = {"0.10": "#0072B2", "0.20": "#D55E00", "0.30": "#009E73", "0.40": "#CC79A7"}
MK = {"0.10": "o", "0.20": "s", "0.30": "^", "0.40": "D"}
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "axes.linewidth": 0.8})
z = np.load("out/report_20261103/ring_cap/modello_collasso.npz")
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), layout="constrained", sharex=True)
for P, c in COL.items():
    d = z[f"P{P}"]
    d = d[d[:, 1] > 0.3]   # sotto: massimo piu' vicino a Q_FF del primo nodo in Q, o cupola nulla
    D1 = float(z[f"D{P}"][0])
    a.plot(d[:, 0], d[:, 1], "-", marker=MK[P], color=c, ms=4, lw=1.3, label=f"$P = {P}$, modello")
    b.plot(d[:, 0], d[:, 2], "-", marker=MK[P], color=c, ms=4, lw=1.3)
    a.plot(D1, TAB[P][0], marker=MK[P], mfc="none", mec=c, ms=11, mew=1.6, ls="none", zorder=5)
    b.plot(D1, TAB[P][1], marker=MK[P], mfc="none", mec=c, ms=11, mew=1.6, ls="none", zorder=5)
a.plot([], [], "o", mfc="none", mec="0.3", ms=9, mew=1.4, ls="none", label="tabella, stato reale")
a.set(xscale="log", xlabel="larghezza delle linee $D$ (in unità di $Q_{FF}$)", ylabel=r"altezza della cupola [$10^{-5}$]", ylim=(0.3, 130), yscale="log")
b.set(xscale="log", xlabel="larghezza delle linee $D$ (in unità di $Q_{FF}$)", ylabel=r"massimo a $Q/Q_{FF}$", ylim=(0.998, 1.05))
a.legend(frameon=False, fontsize=9.5, loc="lower center")
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=170)
print(f"{OUT}.png")
