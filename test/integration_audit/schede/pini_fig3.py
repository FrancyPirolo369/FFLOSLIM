#!/usr/bin/env python3
"""Pendenza di [Gamma(Q, 0)]^-1 di Pini, Pieri, Calvanese Strinati, PRB 107, 054505, Fig. 3: curve vettoriali lette dal PDF (pdftocairo -svg), non digitalizzate.
I vertici possono essere campionamento del grafico e non i Q calcolati: la posizione del picco e' nota entro il passo fra i vertici.
Uso (radice di SLIM): python3 test/integration_audit/schede/pini_fig3.py   Figura: out/report_20261103/mini_sct/confronto/6_pini_pendenza.png"""
import os
import re
import subprocess
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PDF = "/home/francy/Desktop/self-c/biblio/Pini2023.pdf"
OUT = "out/report_20261103/mini_sct/confronto/6_pini_pendenza"
COL = {0.434: "rgb(0%, 0%, 100%)", 0.640: "rgb(54.116821%, 16.862488%, 88.626099%)", 0.700: "rgb(19.607544%, 80.39093%, 19.607544%)",
       0.800: "rgb(100%, 54.901123%, 0%)", 0.900: "rgb(100%, 0%, 0%)"}
# Assi della Fig. 3 nella pagina: Q = 0 a x 96.7599, Q = 1.4 a x 262.2835; Gamma^-1 = 0 a y 193.0561, 0.008 a y 65.7291
A, D, X0, SX, Y0, SY = 0.999153, 791.664407, 96.759931, (262.283537 - 96.759931) / 1.4, 193.056132, (193.056132 - 65.729128) / 0.008

with tempfile.TemporaryDirectory() as t:
    f = os.path.join(t, "p6.svg")
    subprocess.run(["pdftocairo", "-svg", "-f", "6", "-l", "6", PDF, f], check=True)
    tags = re.findall(r"<path[^>]*?/?>", open(f).read())

curve = {}
for p, c in COL.items():
    best = None
    for t in tags:
        if f'stroke="{c}"' not in t or "stroke-width=\"0.938\"" not in t or f"-0.999153, 0, {D}" not in t:
            continue
        n = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", re.search(r' d="([^"]+)"', t).group(1))]
        x, y = np.array(n[0::2]), np.array(n[1::2])
        if x.max() * A > 262.3 or x.min() * A < X0 - 1:         # lo stesso colore compare nella Fig. 4
            continue
        if best is None or x.size > best[0].size:
            best = (x, y)
    x, y = best
    Q = (A * x - X0) / SX
    G = (Y0 - (D - A * y)) / SY
    o = np.argsort(Q)
    curve[p] = (Q[o], G[o])

INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
TINTE = {0.434: "#2563a8", 0.640: "#c8551b", 0.700: "#0f766e", 0.800: "#7c3aed", 0.900: "#6b7280"}
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 13, "axes.titlecolor": INK})
fig, ax = plt.subplots(figsize=(9.5, 5.4), layout="constrained")
print("   p    Q_FF/kF  vertici  pendenza massima fra Q/Q_FF    minimo a Q/Q_FF")
for p, (Q, G) in curve.items():
    qf = (1 + p) ** (1 / 3) - (1 - p) ** (1 / 3)
    k = np.flatnonzero((np.diff(Q) > 1e-6) & (Q[:-1] > 0.6 * qf) & (Q[1:] < 1.4 * qf) & (G[:-1] < 0.0079) & (G[1:] < 0.0079))
    s = (G[k + 1] - G[k]) / (Q[k + 1] - Q[k])
    i = int(np.argmin(s))
    # per Q_FF piccolo il minimo cercato e' quello dopo Q_FF: a p > p_L il minimo assoluto e' a Q = 0
    d = (Q > qf) & (Q < 1.4 * qf)
    print(f" {p:.3f}   {qf:.4f}  {Q.size:5d}     {Q[k[i]] / qf:.3f} - {Q[k[i] + 1] / qf:.3f}            {Q[d][int(np.argmin(G[d]))] / qf:.3f}")
    mid = 0.5 * (Q[k] + Q[k + 1]) / qf
    ax.plot(mid, s / abs(s[i]), "-o", color=TINTE[p], lw=1.8, ms=3.4, label=f"$p_c$ = {p:.3f}")
ax.axvline(1, color=INK, lw=1, ls=":")
ax.axhline(0, color=INK, lw=0.7)
ax.set(xlim=(0.75, 1.25), ylim=(-1.08, 1.0), xlabel="$Q/|k_{F\\uparrow}-k_{F\\downarrow}|$", ylabel="slope of $\\Gamma^{-1}(Q,0)$, scaled to its steepest value",
       title="Pini et al., PRB 107, 054505, Fig. 3: the slope peaks at $Q_{FF}$")
ax.grid(color=GRID, lw=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
for e in ("png", "pdf"):
    fig.savefig(f"{OUT}.{e}", dpi=140)
print(OUT + ".png")
