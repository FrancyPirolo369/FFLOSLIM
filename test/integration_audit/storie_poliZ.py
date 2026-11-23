#!/usr/bin/env python3
"""Storie dello sweep a g fisso in Matsubara su Leonardo (sct_poli G_FISSO = 0.0877, 13 nov; storie M<P>poliZp0p088), 18 nov 2026.
Per ogni P, iterazione per iterazione: distanza d (Gamma^-1 = Pi - max Pi - d), g del passo meno g fissato, larghezza D d'uscita,
Z del minoritario a w = 1e-4.  Uso (radice di SLIM): python3 test/integration_audit/storie_poliZ.py [CARTELLA]
Uscita: CARTELLA/analisi/storie_poliZ.{png,pdf} e storie_poliZ.txt"""
import glob
import os
import re
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 10.5, "axes.labelsize": 11.5, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "legend.fontsize": 8.5, "axes.linewidth": 1.0, "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 1.5, "legend.frameon": False,
})
C = sys.argv[1] if len(sys.argv) > 1 else "out/leonardo_poliZ"
G = 0.0877
pat = re.compile(r"\[M(?P<P>[\d.]+)poliZp0p088 it(?P<it>\d+)\] cupola (?P<cup>[-\d.e]+)e-5 a (?P<x>[\d.]+) Q_FF, D (?P<din>[\d.]+) -> "
                 r"(?P<dout>[\d.]+), g ciclo (?P<g>[-+\d.]+).*?Z\(w 1e-6,1e-4,1e-2\) up [\d.e-]+/(?P<zu>[\d.e-]+)/[\d.e-]+ m\* [\d.]+ dn "
                 r"[\d.e-]+/(?P<zd>[\d.e-]+)/.*?distanza (?P<d>[-\d.e+]+)")
dati = {}
for f in sorted(glob.glob(f"{C}/M0.*poliZp0p088.log")):
    r = [m.groupdict() for m in pat.finditer(open(f).read())]
    if r:
        P = float(r[0]["P"])
        dati[P] = {k: np.array([float(x[k]) for x in r]) for k in ("it", "d", "g", "dout", "zd", "zu", "cup")}
cmap = mpl.colormaps["viridis"]
Ps = sorted(dati)
col = {P: cmap(0.05 + 0.85 * i / max(1, len(Ps) - 1)) for i, P in enumerate(Ps)}
fig, ax = plt.subplots(1, 3, figsize=(13.4, 4.0), layout="constrained")
for P in Ps:
    x = dati[P]
    n = np.arange(1, x["d"].size + 1)
    ax[0].semilogy(n, x["d"], color=col[P], label=f"P = {P:.2f}")
    ax[1].plot(n, x["g"] - G, color=col[P])
    ax[2].semilogy(n, np.clip(x["zd"], 1e-4, 2), color=col[P])
ax[0].axhline(1e-7, color="0.5", lw=0.8, ls=":")
ax[0].text(45, 1.4e-7, "pavimento G_DMIN", ha="right", fontsize=8.5, color="0.4")
ax[0].set(xlabel="iterazione", ylabel=r"distanza $d$", title=r"$\Gamma^{-1} = \Pi - \max\Pi - d$", ylim=(5e-8, 0.3))
ax[1].axhline(0, color="0.5", lw=0.8, ls="--")
ax[1].set(xlabel="iterazione", ylabel=r"$g_{\rm passo} - g_{\rm fisso}$", title="coupling del passo", ylim=(-1.3, 0.2))
ax[2].set(xlabel="iterazione", ylabel=r"$Z_\downarrow(k_F,\ \omega = 10^{-4})$", title="residuo del minoritario", ylim=(1e-3, 2))
ax[0].legend(ncol=2, loc="lower left")
for a in ax:
    a.minorticks_on()
    a.tick_params(direction="in", top=True, right=True, which="both")
os.makedirs(f"{C}/analisi", exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(f"{C}/analisi/storie_poliZ.{ext}", dpi=200)
righe = []
for P in Ps:
    x = dati[P]
    fermo = np.abs(x["g"][-3:] - G).max() < 2e-4 and np.ptp(x["d"][-3:]) < 0.05 * x["d"][-1]
    righe.append(f"P {P:.2f}: {x['d'].size} it, d it1 {x['d'][0]:.2e}, d min {x['d'].min():.1e} (it {int(np.argmin(x['d'])) + 1}), "
                 f"d finale {x['d'][-1]:.2e}, D it1 -> {x['dout'][0]:.4f}, finale {x['dout'][-1]:.4f}, Zdn finale {x['zd'][-1]:.4f}, "
                 f"{'CONVERGENTE' if fermo else 'non ferma'}")
open(f"{C}/analisi/storie_poliZ.txt", "w").write("\n".join(righe) + "\n")
print("\n".join(righe))
print(f"{C}/analisi/storie_poliZ.png")
