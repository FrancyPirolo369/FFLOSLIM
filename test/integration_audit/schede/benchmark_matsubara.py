#!/usr/bin/env python3
"""Benchmark: ciclo indipendente in Matsubara contro pipeline, 4 nov sera.  Valori dal quadro; da aggiornare quando i punti si fermano."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.environ.setdefault("NWT", "25"); os.environ.setdefault("NOMG", "26")
sys.path.insert(0, "test/integration_audit")
import sct_radiale as s

INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"
BLU, ARA, VER, VIO = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "legend.frameon": False, "lines.linewidth": 1.8})
# P: g, cupola, Q*/Q_FF
SK = {0.05: (-3.2832, 90.3, 1.0108), 0.10: (-2.4180, 108.6, 1.0195), 0.15: (-1.8399, 97.1, 1.0331), 0.20: (-1.3601, 73.5, 1.0453), 0.25: (-0.9114, 43.7, 1.0541), 0.30: (-0.4875, 19.7, 1.0555), 0.35: (-0.1089, 6.0, 1.0458), 0.40: (0.1819, 1.4, 1.0338), 0.45: (0.3677, 0.4, 1.0193), 0.50: (0.5050, 0.2, 1.0146), 0.55: (0.5931, 0.2, 1.0107), 0.60: (0.7204, 0.1, 1.0104), 0.65: (0.8843, None, None), 0.70: (1.0745, None, None), 0.75: (1.3340, None, None)}
FERMI = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.70, 0.75)
M = {0.10: (-2.4481, 104.9, 1.0205), 0.20: (-1.4119, 64.1, 1.0310), 0.40: (0.1131, 2.4, 1.0335)}
T = {0.10: (-2.4448, 93.7, 1.018), 0.20: (-1.3678, 50.0, 1.030), 0.30: (-0.5845, 20.1, 1.037), 0.40: (-0.016, 4.0, 1.034)}
V = {0.50: 0.4416, 0.65: 0.8379, 0.70: 0.9958, 0.75: 1.1452, 0.80: 1.3671}
fig, ax = plt.subplots(2, 2, figsize=(12.5, 8.2), layout="constrained")
LM = dict(ls="-", marker="s", ms=6.5, color=ARA, label="pipeline, pin sul massimo (L6tM)")
LT = dict(ls="-", marker="^", ms=6.5, color=VER, label="pipeline, pin a Q_FF (L6tT, con anello)")
LV = dict(ls="-", marker="D", ms=5, color=VIO, label="pipeline, altra ricetta (v30L)")


def serie(a, j):
    x = [p for p in sorted(SK) if SK[p][j] is not None]
    a.plot(x, [SK[p][j] for p in x], color=BLU, lw=2.2, zorder=4)
    f = [p for p in x if p in FERMI]
    n = [p for p in x if p not in FERMI]
    a.plot(f, [SK[p][j] for p in f], ls="none", marker="o", ms=9, color=BLU, mec=SURF, mew=1.5, zorder=5, label="Matsubara, fermo")
    a.plot(n, [SK[p][j] for p in n], ls="none", marker="o", ms=9, mfc=SURF, mec=BLU, mew=2, zorder=5, label="Matsubara, non ancora fermo")


a = ax[0, 0]
Pl = np.linspace(0.03, 0.75, 70)
a.plot(Pl, [s.g_di(s.chi_libero(p)) for p in Pl], color=MUTED, lw=1.3, ls=(0, (4, 3)), label="linea libera (Σ = 0)")
a.plot(sorted(T), [T[p][0] for p in sorted(T)], **LT)
a.plot(sorted(M), [M[p][0] for p in sorted(M)], **LM)
a.plot(sorted(V), [V[p] for p in sorted(V)], **LV)
serie(a, 0)
a.set(title="Linea critica g_c(P)", xlabel="P", ylabel="g_c")
a.legend(fontsize=8.5, loc="lower right")

a = ax[0, 1]
d = {"L6tM": [(p, SK[p][0] - M[p][0]) for p in sorted(M)], "L6tT": [(p, SK[p][0] - T[p][0]) for p in sorted(T)], "v30L": [(p, SK[p][0] - V[p]) for p in (0.50, 0.65, 0.70, 0.75)]}
a.axhline(0, color=MUTED, lw=0.9)
a.axhspan(-0.05, 0.05, color=BLU, alpha=0.07, lw=0)
a.plot(*zip(*d["L6tT"]), **{**LT, "label": "contro L6tT, pin a Q_FF"})
a.plot(*zip(*d["L6tM"]), **{**LM, "label": "contro L6tM, pin sul massimo"})
a.plot(*zip(*d["v30L"]), **{**LV, "label": "contro v30L"})
a.annotate("banda ±0.05", (0.62, 0.051), color=MUTED, fontsize=9, va="bottom")
a.set(title="Scarto g Matsubara − g pipeline", xlabel="P", ylabel="Δg", xlim=(0.05, 0.78))
a.legend(fontsize=8.5, loc="upper left")

a = ax[1, 0]
a.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
a.annotate("Q_FF = kF↑ − kF↓", (0.585, 1.0015), color=MUTED, fontsize=9, ha="right", va="bottom")
a.plot(sorted(T), [T[p][2] for p in sorted(T)], **LT)
a.plot(sorted(M), [M[p][2] for p in sorted(M)], **LM)
serie(a, 2)
a.set(title="Posizione del massimo", xlabel="P", ylabel="Q*/Q_FF", ylim=(0.995, 1.065))
a.legend(fontsize=8.5, loc="upper right")

a = ax[1, 1]
a.axhspan(0.05, 1.5, color=MUTED, alpha=0.12, lw=0)
a.annotate("sotto il rumore di griglia (~1.5e-5)", (0.04, 1.1), color=MUTED, fontsize=9, va="top")
a.plot(sorted(T), [T[p][1] for p in sorted(T)], **LT)
a.plot(sorted(M), [M[p][1] for p in sorted(M)], **LM)
serie(a, 1)
a.set(title="Altezza della cupola sopra Q_FF", xlabel="P", ylabel="cupola (1e-5)", yscale="log", ylim=(0.05, 250))
a.legend(fontsize=8.5, loc="upper right")
out = "out/report_20261103/benchmark_matsubara.png"
fig.savefig(out, dpi=125)
print("scritto", out)
