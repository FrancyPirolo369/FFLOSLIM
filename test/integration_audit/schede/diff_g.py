#!/usr/bin/env python3
"""g_c Matsubara - g_c pipeline (frequenze reali) sui punti Matsubara fermi, linea M<P>w (quadro 9 nov, g fine).
Due riferimenti per la pipeline: G_PIPE del quadro (pin sul massimo come Matsubara; a .10/.20 solo 2 e 5 iterazioni L6tM) e la linea del 3 nov
(Thouless esatta sulle cube convergenti, a P_eff, interpolata alla P nominale).  In piu' .75 a delta 1e-4 (Matsubara d4 contro pipeline d1e4).
Uso (radice di SLIM): python3 test/integration_audit/schede/diff_g.py    Figura: out/report_20261103/mini_sct/confronto/9_dg_pipeline.png"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import Akima1DInterpolator

OUT = "out/report_20261103/mini_sct/confronto/9_dg_pipeline"
MATS = {0.10: -2.4186, 0.20: -1.3609, 0.30: -0.4778, 0.40: 0.2112, 0.50: 0.4994, 0.60: 0.7493, 0.65: 0.8953, 0.70: 1.0626, 0.75: 1.2483, 0.80: 1.4531, 0.85: 1.7526}
NON_FERMI = {0.40}           # Matsubara quasi ferma
G_PIPE = {0.10: -2.448, 0.20: -1.412, 0.40: 0.113, 0.50: 0.442, 0.65: 0.840, 0.70: 1.002, 0.75: 1.148, 0.80: 1.370, 0.85: 1.528}
POCHE_IT = {0.10, 0.20}          # pipeline a pin sul massimo con 2 e 5 iterazioni
LINEA = [(0.1000, -2.4385), (0.2005, -1.3629), (0.2998, -0.5815), (0.3974, -0.0201), (0.5020, 0.4519), (0.6000, 0.6854), (0.6520, 0.8421),
         (0.7027, 1.0062), (0.7489, 1.1502), (0.8039, 1.3669), (0.8539, 1.5417), (0.9032, 1.7044), (0.9500, 1.9362)]
D4 = (0.75, 1.0679 - 1.056)      # delta 1e-4

lp, lg = np.array(LINEA).T
linea = Akima1DInterpolator(lp, lg, method="makima")
P = np.array(sorted(MATS))
d_pipe = np.array([MATS[p] - G_PIPE.get(p, np.nan) for p in P])
d_lin = np.array([MATS[p] - float(linea(p)) for p in P])
print("   P    Mats - G_PIPE   Mats - linea 3 nov")
for p, a, b in zip(P, d_pipe, d_lin):
    print(f"  {p:.2f}   {a:+.3f}{'*' if p in POCHE_IT else ' '}        {b:+.3f}")
print(f"  .75 delta 1e-4: {D4[1]:+.3f}     (* pipeline con poche iterazioni)")

BLU, GRIGIO, VERDE, INK, MUTED, GRID = "#2563a8", "#6b7280", "#0f766e", "#1f2430", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 12.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 13.5, "axes.titlecolor": INK})
fig, ax = plt.subplots(figsize=(9.6, 5.4), layout="constrained")
ax.axhline(0, color=INK, lw=1)
ax.plot(P, d_lin, "--", color=GRIGIO, lw=1.5, zorder=2)
for p, d in zip(P, d_lin):
    ax.plot([p], [d], "s", ms=6, mfc="white" if p in NON_FERMI else GRIGIO, mec=GRIGIO if p in NON_FERMI else "white", mew=1.2, zorder=3)
ax.plot([], [], "--s", color=GRIGIO, lw=1.5, ms=6, label="vs pipeline line of Nov 3 (exact Thouless on converged cubes)")
ok = np.isfinite(d_pipe)
ax.plot(P[ok], d_pipe[ok], "-", color=BLU, lw=2.2, zorder=4)
for p, d in zip(P[ok], d_pipe[ok]):
    ax.plot([p], [d], "o", ms=8.5, mfc="white" if p in POCHE_IT | NON_FERMI else BLU, mec=BLU, mew=1.6, zorder=5)
ax.plot([], [], "-o", color=BLU, lw=2.2, ms=8.5, label="vs pipeline, pin on the maximum (open: one side not converged)")
ax.plot([D4[0]], [D4[1]], "D", ms=9, mfc=VERDE, mec="white", mew=1.2, zorder=6, label="$\\delta=10^{-4}$, both codes")
ax.annotate(f"{d_pipe[-1]:+.2f}", (P[-1], d_pipe[-1]), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=11.5)
ax.annotate(f"{D4[1]:+.3f}", D4, xytext=(10, -2), textcoords="offset points", ha="left", va="center", color=INK, fontsize=11.5)
ax.set(xlim=(0.05, 0.9), ylim=(-0.03, 0.26), xlabel="polarization $P$", ylabel="$g_c^{\\,\\mathrm{Matsubara}}-g_c^{\\,\\mathrm{pipeline}}$",
       title="Matsubara minus real-frequency pipeline, converged points, $\\delta=10^{-6}$, 2D")
ax.grid(color=GRID, lw=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=11)
for e in ("png", "pdf"):
    fig.savefig(f"{OUT}.{e}", dpi=140)
print(OUT + ".png")
