#!/usr/bin/env python3
"""Cosa si muove e cosa no: per ogni storia M<P><SUF>, dal log, a ogni iterazione
  |D usc - D ingr| / D ingr   (soglia di arresto STOP_TOL 5e-4)
  |g ciclo(it) - g ciclo(it-1)|   (soglia STOP_G 2e-4)
  frazione di nodi con W_up < 0 tagliata
Le linee verticali sottili segnano un rilancio (riga "== job" nel log).
Uso (radice di SLIM): SUF=w3 python3 test/integration_audit/schede/traiettorie.py    Figura: out/report_20261103/mini_sct/confronto/13_traiettorie_<SUF>.png"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct"
SUF = os.environ.get("SUF", "w3")
PS = ["0.65", "0.70", "0.75", "0.80", "0.85", "0.90", "0.95", "0.97"]
COL = dict(zip(PS, ("#c6dbef", "#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b", "#d94801")))
INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"


def leggi(P):
    f = f"{R}/M{P}{SUF}.log"
    if not os.path.exists(f):
        return None
    t = open(f, errors="ignore").read()
    it, dd, dg, wneg, rilanci = [], [], [], [], []
    n, g_prima, d_in = 0, None, None
    for riga in t.splitlines():
        if riga.startswith("== job") and "giro" in riga:
            rilanci.append(n + 0.5)
        m = re.search(r"\] cupola [-\d.]+e-5 a [\d.]+ Q_FF, D ([\d.]+)", riga)
        if m:
            d_in = float(m.group(1))
            continue
        m = re.match(r"\s+uscita D ([\d.]+)", riga)
        if m and d_in:
            n += 1
            it.append(n)
            dd.append(abs(float(m.group(1)) - d_in) / d_in)
            continue
        m = re.match(r"\s+g ciclo ([-+][\d.]+)", riga)
        if m:
            g = float(m.group(1))
            dg.append(abs(g - g_prima) if g_prima is not None else np.nan)
            g_prima = g
            continue
        m = re.search(r"W<0 tagliata: frazione nodi up ([\d.]+)", riga)
        if m:
            wneg.append(float(m.group(1)))
    k = min(len(it), len(dg), len(wneg))
    return dict(it=np.array(it[:k]), dd=np.array(dd[:k]), dg=np.array(dg[:k]), w=np.array(wneg[:k]), ril=rilanci[1:], g=g_prima)


plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 12.5, "axes.titlecolor": INK})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), layout="constrained")
riassunto = []
for P in PS:
    v = leggi(P)
    if v is None or not v["it"].size:
        continue
    c = COL[P]
    ax[0].semilogy(v["it"], v["dd"], "-o", color=c, lw=1.8, ms=4, label=f"P = {P}")
    ax[1].semilogy(v["it"], v["dg"], "-o", color=c, lw=1.8, ms=4)
    ax[2].plot(v["it"], v["w"], "-o", color=c, lw=1.8, ms=4)
    for a in ax:
        for x in v["ril"]:
            a.axvline(x, color=c, lw=0.6, ls=":")
    riassunto.append(f"  {P}: {v['it'][-1]:3d} it, |dD|/D {v['dd'][-1]:.1e}, |dg| {v['dg'][-1]:.1e}, W<0 up {v['w'][-1]:.3f}, g ciclo {v['g']:+.4f}")
ax[0].axhline(5e-4, color=INK, lw=1, ls="--")
ax[0].text(0.99, 5e-4, " soglia 5e-4", transform=ax[0].get_yaxis_transform(), ha="right", va="bottom", color=INK, fontsize=10.5)
ax[1].axhline(2e-4, color=INK, lw=1, ls="--")
ax[1].text(0.99, 2e-4, " soglia 2e-4", transform=ax[1].get_yaxis_transform(), ha="right", va="bottom", color=INK, fontsize=10.5)
ax[0].set(title="$|D_{out}-D_{in}|/D_{in}$ (damping at $k_F$)", xlabel="iteration", ylabel="relative change per iteration")
ax[1].set(title="$|g_{cycle}(it)-g_{cycle}(it-1)|$", xlabel="iteration")
ax[2].set(title="fraction of $W_\\uparrow<0$ nodes cut", xlabel="iteration", ylim=(0, None))
for a in ax:
    a.grid(color=GRID, lw=0.7)
    a.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=10.5, ncol=2)
fig.suptitle(f"What is still moving: Matsubara histories M<P>{SUF}  (dotted lines = job restarts)", color=INK, fontsize=14, fontweight="bold")
out = f"{R}/confronto/13_traiettorie_{SUF}"
for e in ("png", "pdf"):
    fig.savefig(f"{out}.{e}", dpi=140)
print("\n".join(riassunto))
print(out + ".png")
