#!/usr/bin/env python3
"""Diagramma di fase T = 0 (accoppiamento g, polarizzazione P): linea di instabilita' del normale dal ciclo Matsubara sct_poli (run
"buono": storie poliKL, griglia KR 32, resto pieno, delta 1e-6) contro la pipeline in frequenze reali.  Forma del marcatore = natura
dell'instabilita' (Q* ~ Q_FF: FFLO; Q* -> 0: uniforme).  A P 0.95/0.97 la freccia porta alla polarizzazione effettiva
P_eff = (n_up - n_dn)/(n_up + n_dn) con le densita' del ciclo (mu fisso; coda di Tan con G vestite, 12 nov).
Valori: dal quadro del 12 nov (le P basse poliKL non sono ancora in locale); se i log poliKL ci sono, l'ultimo g ciclo li sostituisce.
Uscita: out/matsubara_buono/diagramma_fase.png (da X_FFLO_SLIM)."""
import os, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct"
# P: (g_c, Q*/Q_FF)  -- run poliKL, tutti FERMI (quadro 12 nov)
MATS = {0.10: (-2.42593, 1.0195), 0.20: (-1.37265, 1.0453), 0.40: (0.08772, 1.0358), 0.65: (0.85747, 0.0014),
        0.75: (1.15573, 0.0012), 0.85: (1.48929, 0.0010), 0.90: (1.70291, 0.0009), 0.95: (1.94821, 0.0009), 0.97: (2.09763, 0.0008)}
for P in list(MATS):
    f = f"{R}/M{P:.2f}poliKL.log"
    if os.path.exists(f):
        v = re.findall(r"\] cupola \S+ a ([\d.]+) Q_FF.*?g ciclo ([-+][\d.]+)", open(f, errors="ignore").read())
        if v:
            MATS[P] = (float(v[-1][1]), float(v[-1][0]))
PIPE = {0.10: -2.448, 0.20: -1.412, 0.40: 0.113, 0.50: 0.442, 0.65: 0.840, 0.70: 1.002, 0.75: 1.148, 0.80: 1.370,
        0.85: 1.528, 0.90: 1.694, 0.95: 1.936, 0.97: 1.990}
PEFF = {0.95: 0.942, 0.97: 0.958}                      # n/lib up 1.005 / 1.007, dn 1.18 / 1.43 (tan_vestita, k_c 2-6)

C_PIPE, C_MATS = "#2a78d6", "#eb6834"
TXT, MUTO, SUP, GRIGLIA = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTO, "axes.labelcolor": TXT, "xtick.color": MUTO, "ytick.color": MUTO,
                     "axes.facecolor": SUP, "figure.facecolor": SUP, "axes.grid": True, "grid.color": GRIGLIA, "grid.linewidth": 0.6})
fig, ax = plt.subplots(figsize=(8.4, 6.6))
pp = np.array(sorted(PIPE))
ax.plot([PIPE[p] for p in pp], pp, color=C_PIPE, lw=2, marker="o", ms=5, label="pipeline (frequenze reali)", zorder=3)
pm = np.array(sorted(MATS))
gm = np.array([MATS[p][0] for p in pm])
ffl = np.array([MATS[p][1] > 0.5 for p in pm])
ax.plot(gm, pm, color=C_MATS, lw=1.2, zorder=4)
ax.scatter(gm[ffl], pm[ffl], s=80, marker="o", color=C_MATS, edgecolor=SUP, linewidth=1.5, zorder=5,
           label="Matsubara sct_poli, instabilità FFLO (Q* ≈ 1.02–1.05 Q_FF)")
ax.scatter(gm[~ffl], pm[~ffl], s=70, marker="s", color=C_MATS, edgecolor=SUP, linewidth=1.5, zorder=5,
           label="Matsubara sct_poli, instabilità a Q* → 0")
for P, pe in PEFF.items():
    g = MATS[P][0]
    ax.annotate("", xy=(g, pe), xytext=(g, P), arrowprops=dict(arrowstyle="->", color=MUTO, lw=1.2), zorder=6)
    ax.scatter([g], [pe], s=60, marker="s", facecolor=SUP, edgecolor=C_MATS, linewidth=1.8, zorder=6)
ax.scatter([], [], s=60, marker="s", facecolor=SUP, edgecolor=C_MATS, linewidth=1.8, label="P effettiva (densità del ciclo, μ fisso)")
for P in pm:
    if P > 0.92:
        continue                                        # etichette di 0.95/0.97 nel riquadro ingrandito
    g = MATS[P][0]
    d = g - PIPE[P]
    ax.annotate(f"{d:+.3f}", (g, P), textcoords="offset points", xytext=(10, -4), fontsize=8, color=MUTO)
# riquadro ingrandito sulle P alte
ins = ax.inset_axes([0.06, 0.60, 0.36, 0.30])
ins.plot([PIPE[p] for p in pp], pp, color=C_PIPE, lw=2, marker="o", ms=5, zorder=3)
ins.plot(gm, pm, color=C_MATS, lw=1.2, zorder=4)
ins.scatter(gm[~ffl], pm[~ffl], s=60, marker="s", color=C_MATS, edgecolor=SUP, linewidth=1.5, zorder=5)
for P, pe in PEFF.items():
    g = MATS[P][0]
    ins.annotate("", xy=(g, pe), xytext=(g, P), arrowprops=dict(arrowstyle="->", color=MUTO, lw=1.2), zorder=6)
    ins.scatter([g], [pe], s=50, marker="s", facecolor=SUP, edgecolor=C_MATS, linewidth=1.8, zorder=6)
    ins.annotate(f"P_eff {pe:.3f}", (g, pe), textcoords="offset points", xytext=(8, -10), fontsize=7.5, color=MUTO)
for P in (0.90, 0.95, 0.97):
    g = MATS[P][0]
    ins.annotate(f"{g - PIPE[P]:+.3f}", (g, P), textcoords="offset points", xytext=(-36, 4), fontsize=7.5, color=MUTO)
ins.set_xlim(1.62, 2.18)
ins.set_ylim(0.885, 0.985)
ins.tick_params(labelsize=7.5)
ins.set_title("P alte", fontsize=8, color=MUTO)
ax.indicate_inset_zoom(ins, edgecolor=MUTO, alpha=0.6)
ax.text(-2.2, 0.55, "", color=MUTO)
ax.text(-1.0, 0.93, "normale polarizzato", color=MUTO, fontsize=11)
ax.text(0.9, 0.18, "superfluido", color=MUTO, fontsize=11)
ax.axhspan(0.40, 0.65, color="#efeeea", lw=0, zorder=0)
ax.text(-2.45, 0.43, "fra 0.40 e 0.65 l'instabilità passa da Q_FF a Q → 0", color=MUTO, fontsize=8)
ax.set_xlabel("accoppiamento g")
ax.set_ylabel("polarizzazione P")
ax.set_ylim(0.0, 1.0)
ax.set_title("Diagramma di fase T = 0: linea critica Matsubara contro pipeline (numeri: g Matsubara − g pipeline)",
             color=TXT, fontsize=10)
ax.legend(frameon=False, loc="lower right", fontsize=8.5)
fig.tight_layout()
out = "out/matsubara_buono/diagramma_fase.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150)
print(out)
