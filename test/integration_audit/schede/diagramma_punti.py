#!/usr/bin/env python3
"""Diagramma di fase (P, g) con i punti effettivi delle due serie a coupling fisso (29 nov).
Linea: instabilita' del normale dal ciclo Matsubara (storie poliKL, delta 1e-6; cerchio = Q* ~ Q_FF, quadrato = Q* -> 0).
Punti: stati normali alla d* della radice Matsubara (G = 0.0952 e g = -1.5); Matsubara = g del candidato, frequenze reali = g ESATTO
(static_gamma sulle cube finali, out/integration_audit/statico_rf_20261129/), vuoto se l'esatto non c'e' ancora (allora g del ciclo).
Uscita: out/integration_audit/diagramma_punti_20261129.{png,pdf}.
Uso (da X_FFLO_SLIM):  FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/diagramma_punti.py"""
import glob
import json
import math
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct/"
L = "out/integration_audit/statico_rf_20261129/"
INK, GRIGIO, MATS, RF = "#1f1f1f", "#9a9a9a", "#D55E00", "#0072B2"

# linea critica Matsubara
lin = []
for f in glob.glob(R + "M0.*poliKL.log"):
    P = float(re.search(r"M([\d.]+)poliKL\.log", f).group(1))
    v = re.findall(r"cupola \S+ a ([\d.]+) Q_FF.*?g ciclo ([-+][\d.]+)", open(f, errors="ignore").read())
    if v:
        lin.append((P, float(v[-1][1]), float(v[-1][0])))
lin = np.array(sorted(lin))


def g_loop(d):
    s, g = None, None
    for x in open(d + "/loop.log"):
        m = re.search(r"PAIR: .*shift=([-+\d.e]+)", x)
        if m:
            s = float(m.group(1))
        m = re.search(r"DISTANZA: d=([-+\d.e]+)", x)
        if m and s is not None:
            g = -4 * math.pi * (s + float(m.group(1))) - 0.5 * math.log(2)
    return g


def serie(suf, sfx):
    out = []
    for d in sorted(glob.glob(f"out/cluster/P0p*_{suf}")):
        t = os.path.basename(d)
        P = float("0." + t.split("_")[0][3:])
        c = re.search(r"candidato (\S+)", open(f"{R}radice_P{P:.2f}{sfx}.esito").read()).group(1)
        gm = float([x for x in open(R + c + ".log") if "distanza" in x][-1].split("g stato ")[1].split()[0])
        dd = json.load(open(d + "/config.json"))["delta"]
        ge, esatto = g_loop(d), False
        f = L + t + ".log"
        if os.path.exists(f) and "ESATTA:" in open(f).read():
            righe = open(f).read().split("esatta(eta cube)")[-1].split("ESATTA:")[0].strip().splitlines()
            v = max(float(r.split()[2]) for r in righe if len(r.split()) >= 3)
            ge, esatto = -4 * math.pi * (v + dd) - 0.5 * math.log(2), True
        out.append((P, gm, ge, esatto, dd))
    return out


S = {"G = 0.0952": (serie("pkA", ""), 0.0952), "g = −1.5": (serie("gm150", "_gm150"), -1.5)}
pc = {k: float(np.interp(G, lin[:, 1], lin[:, 0])) for k, (_, G) in S.items()}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ececec", "grid.linewidth": 0.6})
fig = plt.figure(figsize=(14, 8.6), layout="constrained")
gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1])
a = fig.add_subplot(gs[:, 0])
b, c = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])


def linea(ax):
    ax.fill_between(lin[:, 0], lin[:, 1], -4, color="#f4f4f4", zorder=0)
    ax.plot(lin[:, 0], lin[:, 1], "-", color=INK, lw=1.4, zorder=2, label="linea critica, Matsubara (poliKL, δ 1e-6)")
    ff = lin[:, 2] > 0.5
    ax.plot(lin[ff, 0], lin[ff, 1], "o", color=INK, ms=4.5, zorder=3, label="  Q* ≈ Q_FF (FFLO)")
    ax.plot(lin[~ff, 0], lin[~ff, 1], "s", mfc="white", mec=INK, ms=4.5, zorder=3, label="  Q* → 0 (uniforme)")


def punti(ax, k, lab=True):
    pts, G = S[k]
    P = np.array([p[0] for p in pts])
    ax.axhline(G, color=GRIGIO, lw=0.9, ls="--", zorder=1)
    ax.plot(P, [p[1] for p in pts], "o", color=MATS, ms=6.5, mec="white", mew=1.0, zorder=5,
            label="stati normali alla d*: Matsubara" if lab else None)
    pe = [p for p in pts if p[3]]
    pl = [p for p in pts if not p[3]]
    ax.plot([p[0] for p in pe], [p[2] for p in pe], "D", color=RF, ms=6.5, mec="white", mew=1.0, zorder=6,
            label="stati normali alla d*: freq. reali (g esatto)" if lab else None)
    if pl:
        ax.plot([p[0] for p in pl], [p[2] for p in pl], "D", mfc="white", mec=RF, ms=6.5, mew=1.4, zorder=6,
                label="freq. reali, g del ciclo (esatto in calcolo)" if lab else None)


linea(a)
for i, k in enumerate(S):
    punti(a, k, lab=(i == 0))
    a.annotate(f"{k}   (Pc ≈ {pc[k]:.3f} dalla linea)", (0.985, S[k][1]), xytext=(0, 5), textcoords="offset points", ha="right",
               fontsize=9, color="#444444")
a.text(0.72, -1.1, "normale", fontsize=11, color="#777777")
a.text(0.22, 0.9, "instabile\n(appaiamento)", fontsize=11, color="#777777")
a.set_xlim(0.03, 1.0)
a.set_ylim(-3.4, 2.4)
a.set_xlabel("P")
a.set_ylabel("g = ln(1/(k_F a₂D))")
a.set_title("(a) diagramma di fase T = 0 con le due serie a coupling fisso", loc="left")
a.legend(frameon=False, fontsize=8.5, loc="upper left")

for ax, k, xl in ((b, "G = 0.0952", (0.38, 0.93)), (c, "g = −1.5", (0.17, 0.42))):
    linea(ax)
    punti(ax, k)
    pts, G = S[k]
    for P, gm, ge, es, dd in pts:
        ax.annotate(f"{ge - gm:+.4f}", (P, ge), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5,
                    color=RF if es else GRIGIO)
    ys = [p[1] for p in pts] + [p[2] for p in pts]
    ax.set_xlim(*xl)
    ax.set_ylim(min(ys) - 0.006, max(ys) + 0.008)
    ax.axvline(pc[k], color=INK, lw=0.8, ls=":")
    ax.set_xlabel("P")
    ax.set_ylabel("g")
    ax.set_title(f"({'bc'[list(S).index(k)]}) {k}: g dello stato alla d* (numeri: freq. reali − Matsubara)", loc="left", fontsize=9.5)
b.legend(frameon=False, fontsize=8, loc="upper right", handles=b.get_legend_handles_labels()[0][3:],
         labels=b.get_legend_handles_labels()[1][3:])
fig.savefig("out/integration_audit/diagramma_punti_20261129.png", dpi=150)
fig.savefig("out/integration_audit/diagramma_punti_20261129.pdf")
for k, (pts, G) in S.items():
    print(k, f"Pc dalla linea {pc[k]:.4f}")
    for P, gm, ge, es, dd in pts:
        print(f"  P {P:.2f}  d {dd:.3e}  g Mats {gm:+.5f}  g rf {ge:+.5f} ({'esatto' if es else 'ciclo'})  diff {ge - gm:+.4f}")
