#!/usr/bin/env python3
"""N(w)/libero vicino a w = 0 dalle cube (nodi k fitti a kF, non le righe rade della snap), per piu' P, con le posizioni -+wc della geometria; pannello con n(iw) della MSCT.
Uso (radice di SLIM): python3 test/integration_audit/schede/dos_zoom.py SUFFISSO [gamma]"""
import glob, os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "test")
from plot_dos import dos

INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6b68", "#e4e3df", "#fcfcfb"
UP, DN = "#2a78d6", "#eb6834"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "legend.frameon": False, "lines.linewidth": 1.6})
suf = sys.argv[1]
gam = float(sys.argv[2]) if len(sys.argv) > 2 else 3e-4
QTOP = {"0p10": 1.018, "0p20": 1.030, "0p30": 1.037, "0p40": 1.034}
w = np.linspace(-0.04, 0.04, 1601)
fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
axl = list(axs.flat)
for ax, (p, xq) in zip(axl[:4], QTOP.items()):
    P = float(p.replace("p", "."))
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    qff = ku - kd
    wc = (xq - 1) * qff * 2 * ku * 2 * kd / (2 * ku + 2 * kd)
    for spin, c, lab, seg in (("up", UP, "up", +1), ("down", DN, "dn", -1)):
        f = sorted(glob.glob(f"out/cluster/P{p}_{suf}/iter*/next_cubes/A_komega_spin{spin}_*.npz"))[-1]
        N, mu, mass = dos(f, w, gam, 12, 8.0)
        n = 2 * N
        ax.plot(w, n, color=c, label=lab)
        i = int(np.argmin(np.abs(w)))
        fin = np.abs(w) < 0.03
        j = np.flatnonzero(fin)[int(np.argmin(n[fin]))]
        print(f"P {P:.2f} {lab}: {f.split('/')[-3]} N(0)/libero {n[i]:.3f}, minimo {n[j]:.3f} a w = {w[j]:+.4f}; previsto {seg * wc:+.4f}", flush=True)
        ax.axvline(seg * wc, color=c, lw=0.9, ls=(0, (3, 3)))
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set(title=f"P = {P:.2f}, massimo di Π a {xq} Q_FF", xlabel="ω", ylabel="N(ω) / libero")
    ax.legend(loc="lower right", fontsize=8)
# Matsubara
ax = axl[4]
txt = open(sys.argv[3]).read().splitlines() if len(sys.argv) > 3 else []
rows = [[float(x) for x in re.findall(r"[-+]?\d+\.\d+(?:e[-+]\d+)?", l.replace("|", " "))] for l in txt if re.match(r"\s+\d\.\de[-+]\d\d", l)]
if rows:
    r = np.array(rows)
    m = r[:, 0] >= 5e-7
    ax.plot(r[m, 0], r[m, 1], color=UP, marker="o", ms=3.5, label="n up, MSCT")
    ax.plot(r[m, 0], r[m, 3], color=DN, marker="o", ms=3.5, label="n dn, MSCT")
    ref = r[m, 0]
    j = np.argmin(np.abs(ref - 1e-2))
    ax.plot(ref, r[m, 1][j] * (ref / ref[j]) ** (1 / 3), color=MUTED, lw=1.2, ls=(0, (4, 3)), label="ω^(1/3)")
    ax.set(xscale="log", yscale="log", title="Matsubara, MSCT a P = 0.20, pin esatto a Q_FF", xlabel="ω (asse immaginario)", ylabel="n(iω) / libero", ylim=(0.05, 1.3))
    ax.legend(fontsize=8)
axl[5].axis("off")
axl[5].text(0, 0.95, f"Frequenze reali: dalle cube della pipeline, nodi k ~ 8e-4 a kF\n(allargamento di disegno Γ = {gam}).\nLinee tratteggiate: posizioni ∓wc della geometria,\nwc = δQ v↑ v↓ / (v↑ + v↓), velocità nude.\n\nStati L6tT: pin a Q_FF con anello, non validi come\nstati T-matrix. Servono le cube L6tM per il confronto.\n\nMatsubara: n(iω) è la media di N(ν) su |ν| ~ ω; sotto\nω ~ 2e-7 il calo è risoluzione (si sposta col primo nodo in k).", va="top", color=INK)
out = f"out/report_20261103/dos/N_omega_{suf}.png"
fig.savefig(out, dpi=120)
print("scritto", out)
