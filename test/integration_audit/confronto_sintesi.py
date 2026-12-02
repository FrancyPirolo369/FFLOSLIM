#!/usr/bin/env python3
"""Sintesi su tutte le P del confronto Matsubara (sct_poli, poliKL) contro pipeline in frequenze reali (16 nov 2026).
Solo diagnostica: nessuno dei due codici viene toccato.  La pipeline e' portata sull'asse immaginario con la trasformata spettrale
esatta delle sue righe Im Sigma(k, w) (confronto_pipeline.StatoP), Matsubara e' letto direttamente: niente prolungamenti.
Pannelli: (a, b) rapporto degli smorzamenti -Im D(kF, iw) Matsubara/pipeline contro w, minoritario e maggioritario, una curva per P;
(c) ampiezza del minoritario a w = 1 (Matsubara/pipeline) contro exp(2 Delta g): se coincidono, ad alta P le funzioni differiscono
solo perche' i due codici trovano g_c diversi.
Uso (radice di SLIM): python3 test/integration_audit/confronto_sintesi.py      uscita: CP_OUT/sintesi.{png,pdf}"""
import os
import sys

import numpy as np

sys.path[:0] = ["test", "test/integration_audit"]
import confronto_pipeline as cp                            # noqa: E402
from static_gamma import load_cube                         # noqa: E402
import glob                                                # noqa: E402
import matplotlib as mpl                                   # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                            # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 10.5, "axes.labelsize": 11.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 8.5, "axes.linewidth": 1.0, "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 1.6, "legend.frameon": False,
})
OUT = os.environ.get("CP_OUT", "out/freq_reali/confronto_20261116")
PS = [float(x) for x in os.environ.get("CS_P", "0.10 0.20 0.30 0.65 0.75 0.85 0.90 0.95 0.97").split()]
W = np.geomspace(1e-5, 30.0, 70)


def stile(a):
    a.minorticks_on()
    a.tick_params(direction="in", top=True, right=True, which="major", length=5, width=1.0)
    a.tick_params(direction="in", top=True, right=True, which="minor", length=2.5, width=0.8)


righe, dati = [], {}
for P in PS:
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    run = cp.PIPE[P]
    it = cp.ultima_iter(run)
    suf, z, gM, _ = cp.mats(P)
    gP = cp.g_pipe(run, it)
    r = {}
    for spec, kf, cbn in (("up", ku, "up"), ("dn", kd, "down")):
        cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{cbn}*.npz")[0])
        dM = cp.StatoM(z, spec, kf).D(W, [kf])[:, 0]
        dP = cp.StatoP(cb, kf).D(W, [kf])[:, 0]
        r[spec] = dM.imag / dP.imag
    dati[P] = (r, gM - gP)
    i1 = int(np.argmin(np.abs(W - 1.0)))
    righe.append(f"P {P:.2f}  Delta g {gM - gP:+.4f}  exp(2 Dg) {np.exp(2 * (gM - gP)):.3f} | Mats/pipe smorzamento a kF, w 1e-4 1e-3 1e-2 1e-1 1:"
                 + "  dn " + " ".join(f"{np.interp(np.log(w), np.log(W), r['dn']):.3f}" for w in (1e-4, 1e-3, 1e-2, 1e-1, 1.0))
                 + "  up " + " ".join(f"{np.interp(np.log(w), np.log(W), r['up']):.3f}" for w in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)))
    print(righe[-1], flush=True)

cmap = mpl.colormaps["viridis"]
col = {P: cmap(0.08 + 0.84 * (P - min(PS)) / (max(PS) - min(PS))) for P in PS}
fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0), layout="constrained")
for j, (spec, tit) in enumerate((("dn", "minoritario"), ("up", "maggioritario"))):
    a = ax[j]
    for P in PS:
        a.semilogx(W, dati[P][0][spec], color=col[P], label=f"P = {P:.2f}")
    a.axhline(1.0, color="0.45", lw=0.9, ls="--")
    a.axvspan(W[0], 1e-2, color="0.93", zorder=0)
    a.set(xlabel=r"$\omega/E_F$", ylabel=r"$\mathrm{Im}\,D_{\rm Mats}(k_F,i\omega)\,/\,\mathrm{Im}\,D_{\rm pipe}(k_F,i\omega)$",
          title=f"Smorzamento a $k_F$, {tit}", xlim=(W[0], W[-1]), ylim=(0.6, 3.0))
    stile(a)
ax[0].legend(ncol=2, loc="upper right")
a = ax[2]
x = np.array([np.exp(2 * dati[P][1]) for P in PS])
y = np.array([np.interp(0.0, np.log(W), dati[P][0]["dn"]) for P in PS])
a.plot([0.8, 1.35], [0.8, 1.35], color="0.45", lw=0.9, ls="--")
for P, xx, yy in zip(PS, x, y):
    a.plot(xx, yy, "o", ms=7, mfc=col[P], mec="white", mew=0.8)
    a.annotate(f"{P:.2f}", (xx, yy), xytext=(5, -3), textcoords="offset points", fontsize=8.5)
a.set(xlabel=r"$\exp(2\,\Delta g)$,  $\Delta g = g_{\rm Mats} - g_{\rm pipe}$",
      ylabel=r"minoritario a $\omega = 1$: Mats / pipe", title="Ampiezza contro scarto in $g_c$", xlim=(0.88, 1.3), ylim=(0.88, 1.3))
stile(a)
os.makedirs(OUT, exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}/sintesi.{ext}", dpi=200)
open(f"{OUT}/sintesi.txt", "w").write("\n".join(righe) + "\n")
print(f"{OUT}/sintesi.png")
