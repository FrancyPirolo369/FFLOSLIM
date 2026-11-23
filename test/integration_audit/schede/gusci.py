"""Peso di accoppiamento a frequenza fissa W(Q; w) attorno a Q_FF: linee nette contro linee smorzate (P = 0.20, L6tT it4).
Sotto Q_FF le circonferenze non si toccano, sopra si tagliano: picco da un solo lato; la larghezza lo sposta a destra.
Lanciare con: PYTHONPATH=test/integration_audit python3 test/integration_audit/schede/gusci.py"""
import glob

import numpy as np
import matplotlib.pyplot as plt

import comune  # noqa: F401  (porta nella radice di SLIM)
from modello_gusci import peso
from modello_potenze import OM, dalla_riga

OUT = "out/report_20261103/ring_cap/gusci"
RUN, IT = "out/cluster/P0p20_L6tT", 4
GUSCI = [(1e-4, "#08306B"), (1e-3, "#2171B5"), (1e-2, "#6BAED6")]
XS = np.unique(np.concatenate((np.linspace(0.92, 1.16, 241), 1 + np.geomspace(1e-5, 0.16, 120))))

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.linewidth": 0.8})
up = np.load(glob.glob(f"{RUN}/iter{IT:03d}/next_cubes/A_komega_spinup_*.npz")[0], allow_pickle=True)
dn = np.load(glob.glob(f"{RUN}/iter{IT:03d}/next_cubes/A_komega_spindown_*.npz")[0], allow_pickle=True)
mu, md = float(up["mu_up"]), float(up["mu_dn"])
qff = np.sqrt(mu) - np.sqrt(md)
gu, _ = dalla_riga(up, np.sqrt(mu))
gd, _ = dalla_riga(dn, np.sqrt(md))
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained", sharey=True)
for ax, smorza, tit in ((axs[0], 0.0, "linee nette"), (axs[1], 1.0, "linee smorzate (cube)")):
    for w, col in GUSCI:
        a = np.array([w + smorza * float(np.interp(w, OM, gu))])
        b = np.array([w + smorza * float(np.interp(w, OM, gd))])
        v = np.array([peso(x * qff, a, b, mu, md)[0] for x in XS])
        v = v / v.max()
        ax.plot(XS, v, "-", color=col, lw=1.6, label=rf"$\omega = 10^{{{int(np.log10(w))}}}$")
        i = int(np.argmax(v))
        ax.plot(XS[i], v[i], "o", color=col, ms=6, mec="white", mew=0.8, zorder=4)
        print(f"{tit:24s} w = {w:.0e}  massimo a Q/Q_FF = {XS[i]:.4f}")
    ax.axvline(1.0, color="0.45", lw=0.9, ls=":")
    ax.set(xlabel=r"$Q / Q_{FF}$", xlim=(0.92, 1.16), ylim=(0, 1.08), title=tit)
axs[0].set_ylabel(r"$W(Q;\omega)$, normalizzato al massimo")
axs[1].legend(frameon=False, loc="lower right", fontsize=10)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=170)
print(f"{OUT}.png")
