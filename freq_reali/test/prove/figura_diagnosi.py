#!/usr/bin/env python3
"""Figura di sintesi della diagnosi del 16 nov 2026 (freq_reali), dai risultati gia' calcolati in out/prove e dalle tabelle
di ../out/cluster.  (a) ImSigma_dn(k ~ kF, w) a P = 0.30: motore di Sigma contro forza bruta sugli stessi ingressi, run
vecchia (d1e6x, senza --sigma-eps-ir) e ricetta finale (L6tT).  (b) riga statica ReGamma^-1(Q, 0) a P = 0.90: ricetta
prima del 3 nov (hp10drgtO) e ricetta finale (hp10drgtOvs).  (c) riga statica a P = 0.97 (m67ysgtLO it15): righe e curva liscia.
Uso (da freq_reali): python3 test/prove/figura_diagnosi.py      uscita: out/prove/diagnosi_20261116.{png,pdf}"""
import glob
import os
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
from fflo.riga_statica import liscia                       # noqa: E402

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 10.5, "axes.labelsize": 11.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 8.5, "axes.linewidth": 1.0, "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 1.8, "legend.frameon": False,
})
BLU, ROSSO, NERO, GRIGIO = "#1F4FBF", "#E4572E", "#111111", "0.55"
RAD = "../out/cluster"


def stile(a):
    a.minorticks_on()
    a.tick_params(direction="in", top=True, right=True, which="major", length=5, width=1.0)
    a.tick_params(direction="in", top=True, right=True, which="minor", length=2.5, width=0.8)


def riga_motore(run, it):
    z = np.load(f"{RAD}/{run}/iter{it:03d}/density/imsigma_down_checkpoint.npz")
    k, w, im = z["k_sparse"], z["omega"], z["im_sparse"]
    j = int(np.argmin(np.abs(k - 0.7 ** 0.5)))
    o = np.argsort(w)
    return w[o], im[j][o]


def statica(run, P, it=None):
    qff = (1 + P) ** 0.5 - (1 - P) ** 0.5
    fs = sorted(glob.glob(f"{RAD}/{run}/iter*/pairbuild/pair/pair_gamma_table.npz"))
    f = fs[-1] if it is None else f"{RAD}/{run}/iter{it:03d}/pairbuild/pair/pair_gamma_table.npz"
    z = np.load(f)
    q, w = z["q"], z["omega"]
    r0 = z["ReInvGamma"][:, int(np.argmin(np.abs(w)))]
    o = liscia(q, r0, qff, q_max_cerca=2 * qff, kf_dn=(1 - P) ** 0.5)
    return q / qff, r0, o


fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.1), layout="constrained")

# (a) motore contro forza bruta
a = ax[0]
w, im = riga_motore("P0p30_d1e6x", 8)
m = (w > 8e-7) & (w < 0.05)
a.loglog(w[m], -im[m], color=ROSSO, label="motore, run vecchia (d1e6x)")
b = np.load("out/prove/sigma_P0p30_d1e6x_down_prod_griglia.npz")
mb = b["w"] > 0
ob = np.argsort(b["w"][mb])
a.loglog(b["w"][mb][ob], -b["im"][mb][ob], color=NERO, ls="--", label="forza bruta sugli ingressi di d1e6x")
w, im = riga_motore("P0p30_L6tT", 5)
m = (w > 8e-7) & (w < 0.05)
a.loglog(w[m], -im[m], color=BLU, label="motore, ricetta finale (L6tT)")
b = np.load("out/prove/sigma_P0p30_L6tT_down_prod_riga.npz")
mb = b["w"] > 0
a.loglog(b["w"][mb], -b["im"][mb], "o", ms=6.5, mfc="white", mec=NERO, mew=1.3, label="forza bruta sugli ingressi di L6tT")
a.set(xlabel=r"$\omega/E_F$", ylabel=r"$-\mathrm{Im}\,\Sigma_\downarrow(k\simeq k_F,\omega)$", xlim=(1e-6, 0.05), ylim=(1e-7, 0.3),
      title=r"$P = 0.30$: motore di $\Sigma$ contro forza bruta")
a.legend(loc="lower right")
stile(a)

# (b) riga statica a 0.90, due ricette
a = ax[1]
for run, col, lab in (("P0p90_hp10drgtO", ROSSO, "ricetta prima del 3 nov"), ("P0p90_hp10drgtOvs", BLU, "ricetta finale")):
    x, r0, o = statica(run, 0.90)
    m = (x > 1e-6) & (x < 0.2)
    ref = float(np.median(r0[(x > 0.04) & (x < 0.1)]))
    a.plot(x[m], 1e6 * (r0[m] - ref), "o-", ms=3.2, lw=0.9, color=col, label=lab)
a.axhspan(-1, 1, color="0.88", zorder=0)
a.text(0.193, 1.6, r"$\pm\delta$", ha="right", va="bottom", fontsize=9, color="0.35")
a.set(xlabel=r"$Q/Q_{FF}$", ylabel=r"$10^6\,[\mathrm{Re}\,\Gamma^{-1}(Q,0) - \mathrm{livello}]$", xlim=(0, 0.2), ylim=(-32, 22),
      title=r"$P = 0.90$: riga statica, due ricette")
a.legend(loc="lower left")
stile(a)

# (c) riga statica a 0.97 e curva liscia
a = ax[2]
x, r0, o = statica("P0p97_m67ysgtLO", 0.97, 15)
m = x < 0.1
a.plot(x[m], 1e6 * (r0[m] - o["r_star"]), "o", ms=3.6, color=ROSSO, label="righe della tabella")
fin = o["finestre"][0]["finestra"][1] / ((1.97) ** 0.5 - (0.03) ** 0.5)
ml = x <= fin + 1e-9
a.plot(x[ml], 1e6 * (r0[ml] + o["corr"][ml] - o["r_star"]), "-", color=NERO, label="riga liscia (finestra del fit)")
a.axvline(fin, color="0.6", lw=0.8, ls=":")
jg = o["finestre"][0]["riga_grezza"]
a.annotate("pin di oggi", (x[jg], 1e6 * (r0[jg] - o["r_star"])), xytext=(0.03, 14), fontsize=9,
           arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8))
a.axhspan(-1, 1, color="0.88", zorder=0)
a.set(xlabel=r"$Q/Q_{FF}$", ylabel=r"$10^6\,[\mathrm{Re}\,\Gamma^{-1}(Q,0) - \mathrm{massimo\ liscio}]$", xlim=(-0.002, 0.1), ylim=(-12, 36),
      title=r"$P = 0.97$: righe a $Q\to 0$ e riga liscia")
a.legend(loc="upper right")
stile(a)

os.makedirs("out/prove", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"out/prove/diagnosi_20261116.{ext}", dpi=200)
print("out/prove/diagnosi_20261116.png")
