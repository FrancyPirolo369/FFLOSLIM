#!/usr/bin/env python3
"""Quadro d'insieme delle run corrette (*gt, 28 ott): per ogni P, iterazione per iterazione
  g della tabella, sigma0_dn grezzo (Sigma appena calcolata) e mescolato (nella cuba), contact, Q del pin,
  disco ReG^-1(Q,0) dell'ultima tabella con le cube in ingresso scaricate contro la Thouless esatta delle stesse cube,
  e il diagramma di fase con l'ultima iterazione.
Legge out/cluster/<RUN>/loop.log, iterNNN/density/density_results.npz, le tabelle e out/report_2026102{7,8}/exact.
Uso (radice di SLIM): python3 test/integration_audit/gt_overview.py"""
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

RUNS = [("P0p85_cvugt", 0.85), ("P0p90_hp10drgt", 0.90), ("P0p95_hp10drsgt", 0.95), ("P0p97_m67ysgt", 0.97), ("P0p98_m68ysgt", 0.98)]
COLS = {0.85: "#009E73", 0.90: "#CC79A7", 0.95: "#0072B2", 0.97: "#E69F00", 0.98: "#D55E00"}


def exact_inf(path):
    e = np.load(path)
    L = [float(x) for x in e["lams"]]
    qe = np.asarray(e["q"] if "q" in e.files else e["Q"]).ravel()
    F = e["gamma0_inv"][:, None] + e["S_num"] - e["S_free"]
    i16, i20, i24 = (L.index(x) for x in (16.0, 20.0, 24.0))
    r = (F[0, i16] - F[0, i20]) / (F[0, i20] - F[0, i24])
    pw = brentq(lambda s: (16 ** -s - 20 ** -s) / (20 ** -s - 24 ** -s) - r, 0.2, 4.0)
    return qe, F[:, i24] - (F[:, i20] - F[:, i24]) / (20 ** -pw - 24 ** -pw) * 24 ** -pw


plt.rcParams.update({"font.size": 11})
fig, ax = plt.subplots(2, 3, figsize=(22, 13), layout="constrained")
last = {}
for run, P in RUNS:
    d = os.path.join("out/cluster", run)
    if not os.path.exists(os.path.join(d, "loop.log")):
        continue
    col = COLS[P]
    log = open(os.path.join(d, "loop.log")).read()
    pr = {int(i): (float(c), float(s), float(q)) for i, c, s, q in
          re.findall(r"iter (\d+) PAIR: contact=([0-9.]+).*?shift=([-0-9.]+) Q=([-0-9.]+)", log)}
    its = sorted(pr)
    if not its:
        continue
    g = np.array([-4 * np.pi * pr[i][1] - np.log(2) / 2 for i in its])
    ax[0, 0].plot(its, g, "o-", color=col, lw=1.8, ms=6, label=f"P {P:.2f}")
    raw, mix = [], []
    for i in its:
        f = os.path.join(d, f"iter{i:03d}", "density", "density_results.npz")
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True)
            raw.append((i, float(z["alpha_1_sigma0_down"]))); mix.append((i, float(z["alpha_0.4_sigma0_down"])))
    if raw:
        ax[0, 1].plot(*zip(*mix), "o-", color=col, lw=1.8, ms=6, label=f"P {P:.2f} mescolato (cuba)")
        ax[0, 1].plot(*zip(*raw), "x--", color=col, lw=1.0, ms=7)
    c = np.array([pr[i][0] for i in its])
    ax[0, 2].plot(its, 100 * (c / c[0] - 1), "o-", color=col, lw=1.8, ms=6, label=f"P {P:.2f} (it1 {c[0]:.3f})")
    t0 = np.load(glob.glob(os.path.join(d, "iter*", "pairbuild/pair/pair_gamma_table.npz"))[0], allow_pickle=True)
    qff = np.sqrt(float(t0["mu_up"])) - np.sqrt(float(t0["mu_dn"]))
    ax[1, 0].plot(its, [pr[i][2] / qff for i in its], "o-", color=col, lw=1.8, ms=6, label=f"P {P:.2f}")
    # disco dell'ultima tabella con cube in ingresso note
    for i in sorted(its, reverse=True):
        tp = os.path.join(d, f"iter{i:03d}", "pairbuild/pair/pair_gamma_table.npz")
        ex = [f for f in (f"out/report_20261028/exact/exact_{run}_it{i - 1}.npz", f"out/report_20261027/exact/exact_{run}_it{i - 1}.npz") if os.path.exists(f)]
        if os.path.exists(tp) and ex:
            t = np.load(tp, allow_pickle=True)
            q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
            re0 = np.asarray(t["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
            qe, inf = exact_inf(ex[0])
            m = q <= 1.1 * qff
            off = 30 * RUNS.index((run, P))
            ax[1, 1].plot(q[m] / qff, 1e5 * (re0[m] - np.interp(0, q, re0)) - off, "-", color=col, lw=1.5,
                          label=f"P {P:.2f} tabella it{i} (spostata di -{off})")
            tq = np.interp(qe, q, re0)
            err = 1e5 * np.max(np.abs((tq - tq[0]) - (inf - inf[0])))
            ax[1, 1].plot(qe / qff, 1e5 * (inf - inf[0]) - off, "s", color=col, ms=8, mfc="white", mew=1.8,
                          label=f"   esatto (scarto max {err:.1f}e-5)")
            break
    last[P] = (g[-1], len(its), g)
ax[0, 0].set(xlabel="iterazione", ylabel="g (tabella)", title="g per iterazione")
ax[0, 1].set(xlabel="iterazione", ylabel="sigma0_dn", title="sigma0_dn: mescolato (pieno) e grezzo appena calcolato (x tratteggio)")
ax[0, 2].set(xlabel="iterazione", ylabel="contact / contact(it1) - 1 [%]", title="contact")
ax[1, 0].set(xlabel="iterazione", ylabel="Q del pin / qff", title="dove sta il pin (canale Q ~ 0 se < 0.1)")
ax[1, 1].set(xlabel="Q / qff", ylabel="ReG^-1(Q,0) - valore a Q=0 [1e-5], curve spostate",
             title="disco dell'ultima tabella contro la Thouless esatta delle sue cube")
a = ax[1, 2]
OCT27 = {0.85: 1.5491, 0.95: 1.8177, 0.97: 1.9289, 0.98: 1.8787}
D6M = {0.50: 0.4730, 0.60: 0.7008, 0.65: 0.8370, 0.70: 0.9714, 0.75: 1.1785, 0.80: 1.3814}
a.plot([D6M[p] for p in sorted(D6M)], sorted(D6M), "s-", color="0.6", ms=5, lw=1.2, label="21-22 ott (d6m), P <= 0.80")
a.plot([OCT27[p] for p in sorted(OCT27)], sorted(OCT27), "D--", color="0.35", ms=7, mfc="white", lw=1.0, label="27 ott, prima delle cure")
pg = np.linspace(0.80, 0.99, 100)
if 0.85 in last:
    cc = last[0.85][0] - 0.25 * np.log(1 / (1 - 0.85))
    a.plot(0.25 * np.log(1 / (1 - pg)) + cc, pg, ":", color="0.5", lw=1.2, label="guida 1/4 ln 1/(1-P) da 0.85")
for P, (gl, n, gs) in sorted(last.items()):
    a.plot(gs, [P] * len(gs), "-", color=COLS[P], lw=0.8, alpha=0.6)
    a.plot(gl, P, "o", color=COLS[P], ms=11, mfc=COLS[P] if n >= 6 else "white", mew=2)
    a.annotate(f"{gl:.3f} (it{n})", (gl, P), textcoords="offset points", xytext=(8, -12), fontsize=9.5, color=COLS[P])
a.set(xlim=(1.2, 2.2), ylim=(0.74, 1.0), xlabel="g_c", ylabel="P", title="diagramma: ultima iterazione (pieno = >= 6 it)")
for x in ax.ravel():
    x.grid(alpha=0.3, lw=0.5)
    x.legend(frameon=False, fontsize=8.5)
out = "out/report_20261028/gt_overview.png"
fig.savefig(out, dpi=72)
print(out, {P: (round(v[0], 4), v[1]) for P, v in last.items()})
