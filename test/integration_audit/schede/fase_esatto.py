"""Diagramma di fase: g_c della pipeline (tabella) e g_c ESATTO (Thouless in Matsubara sulle cube dell'ultimo stato
disponibile, test/static_gamma.py), con la regola 2D: il maggiore fra Q = 0 e Q = Q_FF.
Lanciare con: python3 test/integration_audit/schede/fase_esatto.py"""
import os

import numpy as np
import matplotlib.pyplot as plt

import comune

# ===== SCEGLI QUI =====
# pipeline: P, g_c (al canale Q = 0 o Q_FF), errore (None = ancora in salita), canale, nota
TABELLA = [(0.10, -2.4574, 0.007, "FFLO", "d1e6x it8, riga Q_FF"), (0.20, -1.3852, 0.007, "FFLO", "d1e6x it8, riga Q_FF"),
           (0.30, -0.5921, 0.007, "FFLO", "d1e6x it8, riga Q_FF"), (0.40, -0.0291, 0.007, "FFLO", "d1e6x"),
           (0.50, 0.4466, 0.009, "FFLO", "v30L it9-16"), (0.60, 0.6854, 0.010, "degenere", "v30L it9-16"),
           (0.65, 0.8388, 0.007, "pBCS", "v30L it5-8"), (0.70, 0.9832, None, "pBCS", "v30L it8"),
           (0.75, 1.1447, 0.007, "pBCS", "v30L it5-8"), (0.80, 1.3677, 0.007, "pBCS", "v30L it5-8"),
           (0.85, 1.5310, 0.0125, "pBCS", "cvugtO it4-10"), (0.90, 1.6968, None, "pBCS", "hp10drgtO it20"),
           (0.95, 1.9362, 0.0213, "pBCS", "hp10drsgtL it11-15"), (0.97, 1.9880, None, "pBCS", "m67ysgtLO it15"),
           (0.98, 1.9972, 0.0512, "pBCS", "forchetta m68ysgtL / a99L"), (0.99, 2.0399, None, "pBCS", "r98w it23")]
# esatto: P, g_c, stato delle cube
ESATTO = [(0.10, -2.4471, "d1e6x it7"), (0.20, -1.3819, "d1e6x it7"), (0.30, -0.5900, "d1e6x it8 vestita"),
          (0.50, 0.4451, "v30L it15"), (0.85, 1.5372, "cvugtO it9"), (0.90, 1.7009, "hp10drgtO it20"),
          (0.98, 2.0471, "a99L ultimo"), (0.99, 2.0210, "r98w it19")]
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

ax.plot([g for P, g, *_ in TABELLA], [P for P, *_ in TABELLA], color="0.6", lw=1)
for P, g, err, ch, _ in TABELLA:
    if err is None:
        ax.plot(g, P, SIMBOLO[ch], color=COLORE[ch], ms=10, mfc="white", mew=2)
        ax.annotate("", xy=(g + 0.18, P), xytext=(g + 0.04, P), arrowprops=dict(arrowstyle="->", color=COLORE[ch]))
    else:
        ax.errorbar(g, P, xerr=err, fmt=SIMBOLO[ch], color=COLORE[ch], ms=9, capsize=3)
ax.plot([g for P, g, _ in ESATTO], [P for P, *_ in ESATTO], "*", color="black", ms=12, mfc="#F0E442", mew=1,
        label="esatto (Thouless in Matsubara sulle cube)", zorder=5)
for ch in ("FFLO", "degenere", "pBCS"):
    ax.plot([], [], SIMBOLO[ch], color=COLORE[ch], label=f"pipeline, {ch}")
ax.plot([], [], "o", color="0.4", mfc="white", mew=2, label="pipeline, ancora in salita")

ax.set(xlim=(-2.9, 2.6), ylim=(0, 1.02), xlabel=r"$g_c$", ylabel="P", title="Linea critica SCT in 2D: pipeline ed esatto")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.grid(alpha=0.3)
righe = [(P, g, np.nan if e is None else e, np.nan) for P, g, e, *_ in TABELLA]
for P, g, _ in ESATTO:
    righe = [(p, gg, e, g if abs(p - P) < 1e-9 else x) for p, gg, e, x in righe]
comune.salva(fig, "fase_esatto", np.array(righe), "P  g_c_pipeline  errore  g_c_esatto (nan = non calcolato)")
