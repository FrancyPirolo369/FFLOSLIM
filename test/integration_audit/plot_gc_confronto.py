#!/usr/bin/env python3
"""g_c(P): ciclo Matsubara sct_poli contro la pipeline in frequenze reali (pin sul massimo) e contro il vecchio ciclo sct_radiale.
Valori dal quadro (test/quadro_poli.sh) dell'11 nov 2026 ~16:30: P basse = storie poliL FERME; P alte = poliKL in corso (iterazione
indicata, g ancora in movimento).  Uscita: out/report_20261110/gc_matsubara_vs_pipeline.png (da X_FFLO_SLIM)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# pipeline in frequenze reali (come quadro_poli.py)
PIPE = {0.10: -2.448, 0.20: -1.412, 0.40: 0.113, 0.50: 0.442, 0.65: 0.840, 0.70: 1.002, 0.75: 1.148, 0.80: 1.370,
        0.85: 1.528, 0.90: 1.694, 0.95: 1.936, 0.97: 1.990}
# sct_poli: (g, iterazione, fermo?)
MATS = {0.10: (-2.42978, 5, True), 0.20: (-1.38285, 15, True), 0.40: (0.06153, 6, True), 0.65: (0.86381, 5, True),
        0.75: (1.16204, 4, False), 0.85: (1.49021, 4, False), 0.90: (1.70428, 4, False), 0.95: (1.93915, 8, False),
        0.97: (2.08687, 5, False)}
# se ci sono i log, l'ultimo "g ciclo" della storia piu' recente (poliKL > poliL > poli) sostituisce i valori qui sopra
import re
R_LOG = os.environ.get("GC_R", "out/report_20261103/mini_sct")
for p in list(MATS):
    for suf in ("poliKL", "poliL", "poli"):
        fl = f"{R_LOG}/M{p:.2f}{suf}.log"
        if os.path.exists(fl):
            tx = open(fl, errors="ignore").read()
            v = re.findall(r"\] cupola .*?g ciclo ([-+][\d.]+)", tx)
            if v:
                MATS[p] = (float(v[-1]), len(v), "convergenza:" in tx[-1500:])
                break
# vecchio ciclo sct_radiale, "g fine" (linea_Mw3/linea_Mw)
VECCHIO = {0.10: -2.4186, 0.20: -1.3609, 0.40: 0.2117, 0.65: 0.8739, 0.75: 1.1861, 0.85: 1.5580, 0.90: 1.8026, 0.95: 2.0849,
           0.97: 2.2144}

C_PIPE, C_MATS, C_OLD = "#2a78d6", "#eb6834", "#8a8984"      # palette di riferimento (slot 1, 2) + grigio per il riferimento vecchio
TXT, MUTO, SUP, GRIGLIA = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTO, "axes.labelcolor": TXT, "xtick.color": MUTO, "ytick.color": MUTO,
                     "axes.facecolor": SUP, "figure.facecolor": SUP, "axes.grid": True, "grid.color": GRIGLIA, "grid.linewidth": 0.6})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.2, 8.0), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1.3]))

pp = np.array(sorted(PIPE))
a1.plot(pp, [PIPE[p] for p in pp], color=C_PIPE, lw=2, marker="o", ms=6, label="pipeline (frequenze reali)", zorder=3)
po = np.array(sorted(VECCHIO))
a1.plot(po, [VECCHIO[p] for p in po], color=C_OLD, lw=1.2, ls="--", marker="s", ms=5, label="Matsubara vecchio (sct_radiale)", zorder=2)
pm = np.array(sorted(MATS))
gm = np.array([MATS[p][0] for p in pm])
fermo = np.array([MATS[p][2] for p in pm])
a1.plot(pm, gm, color=C_MATS, lw=1.2, zorder=4)
a1.scatter(pm[fermo], gm[fermo], s=70, color=C_MATS, edgecolor=SUP, linewidth=1.5, zorder=5, label="Matsubara nuovo (sct_poli), convergito")
a1.scatter(pm[~fermo], gm[~fermo], s=70, facecolor=SUP, edgecolor=C_MATS, linewidth=2, zorder=5, label="Matsubara nuovo, ancora in corso")
a1.set_ylabel("g_c")
a1.legend(frameon=False, loc="upper left", fontsize=9)
a1.set_title("Linea critica: ciclo Matsubara sct_poli contro la pipeline", color=TXT, fontsize=11)

d = np.array([MATS[p][0] - PIPE[p] for p in pm])
dv = np.array([VECCHIO[p] - PIPE[p] for p in pm])
a2.axhline(0.0, color=MUTO, lw=1)
a2.axhspan(-0.05, 0.05, color="#e9e8e4", lw=0, zorder=0)
a2.plot(pm, dv, color=C_OLD, lw=1.2, ls="--", marker="s", ms=5, label="vecchio − pipeline")
a2.plot(pm, d, color=C_MATS, lw=1.2, zorder=4)
a2.scatter(pm[fermo], d[fermo], s=70, color=C_MATS, edgecolor=SUP, linewidth=1.5, zorder=5, label="nuovo − pipeline")
a2.scatter(pm[~fermo], d[~fermo], s=70, facecolor=SUP, edgecolor=C_MATS, linewidth=2, zorder=5)
for p, v, (g, it, f) in zip(pm, d, [MATS[p] for p in pm]):
    a2.annotate(f"{v:+.3f}", (p, v), textcoords="offset points", xytext=(0, 9 if v >= 0 else -15), ha="center", fontsize=8, color=TXT)
a2.set_ylabel("Δg_c rispetto alla pipeline")
a2.set_xlabel("P")
a2.set_ylim(-0.12, 0.26)
a2.legend(frameon=False, loc="upper left", fontsize=9)
a2.text(0.995, 0.03, "fascia grigia: ±0.05", transform=a2.transAxes, ha="right", fontsize=8, color=MUTO)
fig.tight_layout()
out = "out/report_20261110/gc_matsubara_vs_pipeline.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=140)
print(out)
for p in pm:
    print(f"P {p:.2f}: Matsubara {MATS[p][0]:+.5f} (it {MATS[p][1]}{', fermo' if MATS[p][2] else ', in corso'})  pipeline {PIPE[p]:+.3f}"
          f"  diff {MATS[p][0] - PIPE[p]:+.4f}   (vecchio - pipe {VECCHIO[p] - PIPE[p]:+.4f})")
