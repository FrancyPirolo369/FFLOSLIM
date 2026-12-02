"""Diagramma di fase.  Punti: lista PUNTI qui sotto (stessi valori di punti_linea_critica.txt).
Lanciare con: python3 test/integration_audit/schede/fase.py"""
import os

import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
# P, g_c, errore (None = ancora in salita), canale
PUNTI = [(0.10, -2.4687, 0.007, "FFLO"), (0.20, -1.3945, 0.007, "FFLO"), (0.30, -0.5945, 0.007, "FFLO"),
         (0.40, -0.0291, 0.007, "FFLO"), (0.50, 0.4466, 0.009, "FFLO"), (0.60, 0.6854, 0.010, "degenere"),
         (0.65, 0.8388, 0.007, "pBCS"), (0.70, 0.9832, None, "pBCS"), (0.75, 1.1447, 0.007, "pBCS"),
         (0.80, 1.3677, 0.007, "pBCS"), (0.85, 1.5310, 0.0125, "pBCS"), (0.90, 1.6867, None, "pBCS"), (0.95, 1.9362, 0.0213, "pBCS"),
         (0.97, 1.9637, None, "pBCS"), (0.98, 1.9972, 0.0512, "pBCS"), (0.99, 2.0399, None, "pBCS")]
MOSTRA_NSCT = True
MOSTRA_CAMPO_MEDIO = True
# ======================

COLORE = {"FFLO": "#D55E00", "degenere": "#CC79A7", "pBCS": "#0072B2"}
SIMBOLO = {"FFLO": "s", "degenere": "D", "pBCS": "o"}

fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
if MOSTRA_CAMPO_MEDIO:
    e0 = np.geomspace(1e-4, 1.0, 600)
    ax.plot(0.5 * np.log(e0 / 2), e0 * np.sqrt(2 / e0 - 1), color="0.6", lw=1, label="campo medio")
if MOSTRA_NSCT:
    nsct = np.loadtxt(os.path.join("test", "data", "nsct_critical_line.txt"))
    nsct = nsct[np.argsort(nsct[:, 2])]
    for i, ramo in enumerate(np.split(nsct, np.flatnonzero(np.diff(nsct[:, 2]) > 0.5) + 1)):
        ax.plot(ramo[:, 2], ramo[:, 3], "-.", color="0.6", lw=1, label="NSCT" if i == 0 else None)

ax.plot([g for P, g, e, ch in PUNTI], [P for P, g, e, ch in PUNTI], color="0.6", lw=1)
for P, g, err, ch in PUNTI:
    if err is None:                                   # sale ancora: simbolo vuoto e freccia
        ax.plot(g, P, SIMBOLO[ch], color=COLORE[ch], ms=10, mfc="white", mew=2)
        ax.annotate("", xy=(g + 0.18, P), xytext=(g + 0.04, P), arrowprops=dict(arrowstyle="->", color=COLORE[ch]))
    else:
        ax.errorbar(g, P, xerr=err, fmt=SIMBOLO[ch], color=COLORE[ch], ms=9, capsize=3)
for ch in ("FFLO", "degenere", "pBCS"):
    ax.plot([], [], SIMBOLO[ch], color=COLORE[ch], label=ch)

ax.set(xlim=(-2.9, 2.6), ylim=(0, 1.02), xlabel=r"$g_c$", ylabel="P", title="Linea critica SCT in 2D")
ax.legend(frameon=False, loc="upper left")
ax.grid(alpha=0.3)
comune.salva(fig, "fase", np.array([(P, g, np.nan if e is None else e) for P, g, e, ch in PUNTI]), "P  g_c  errore")
