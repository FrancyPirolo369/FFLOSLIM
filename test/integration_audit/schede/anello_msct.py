#!/usr/bin/env python3
"""Cosa succede a Gamma^-1(Q,0) quando la Sigma della MSCT entra nella bolla, P = 0.20.  Bolla con W = f gamma w^(2/3) (R = 0, senza k), piu' lo stato convergente.
f = 0 e' la MSCT; f = 1 e' la prima iterazione di SK0.20_f1.  Uso (radice di SLIM): python3 test/integration_audit/schede/anello_msct.py"""
import os, sys
os.environ.update(NTH=os.environ.get("NTH", "400"), NW=os.environ.get("NW", "200"), NOMG="26", NWT="25")
sys.path.insert(0, "test/integration_audit")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
import mini_sct as m

P = 0.20
mu, md = 1 + P, 1 - P
qff = np.sqrt(mu) - np.sqrt(md)
WT = m.WT
g = m.gamma_msct(P)
FS = [0.0, 0.01, 0.1, 0.3, 1.0]
xs = np.unique(np.concatenate((1 - np.geomspace(1e-4, 0.03, 16), 1 + np.geomspace(1e-5, 0.12, 34), [1.0])))
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.linewidth": 0.8})


def riga(a):
    x, f = a
    w = np.maximum(f * g * WT ** (2 / 3), 1e-300)
    t = (WT, w, 0 * WT)
    return float(m.pi_riga((x * qff, 0.0, t, t, mu, md)).real)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10"))) as ex:
        Y = {f: np.array(list(ex.map(riga, [(x, f) for x in xs], chunksize=2))) for f in FS}
    z = np.load("out/report_20261103/mini_sct/SK0.20_f1.npz")
    col = plt.cm.viridis(np.linspace(0.92, 0.25, len(FS)))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    i0 = int(np.argmin(np.abs(xs - 1)))
    for c, f in zip(col, FS):
        y = 1e5 * (Y[f] - Y[f][i0])
        i = int(np.argmax(y))
        lab = "MSCT: bolla senza W" if f == 0 else (r"bolla con $\Sigma_{\rm MSCT}$" if f == 1 else rf"bolla con ${f}\,\Sigma_{{\rm MSCT}}$")
        print(f"f = {f}: cupola {y[i]:.1f} a {xs[i]:.4f}", flush=True)
        for a in ax[:2]:
            a.plot(xs, y, color=c, lw=1.7)
        ax[2].plot(WT, np.maximum(f * g * WT ** (2 / 3), 1e-30), color=c, lw=1.7, label=f"{lab}: {y[i]:.0f} a {xs[i]:.3f}")
    for a in ax[:2]:
        a.plot(z["xs"], z["p0"], color="black", lw=2, ls=(0, (5, 2)))
    n = (z["ku"].size - 1) // 2
    ax[2].plot(z["wt"], -z["du"][:, n].imag, color="black", lw=2, ls=(0, (5, 2)), label=f"SCT convergente, spin up: {float(z['cupola']):.0f} a {float(z['xtop']):.3f}")
    ax[0].set(xlim=(0.97, 1.12), ylim=(-400, 130), xlabel=r"$Q/Q_{FF}$", ylabel=r"$\Gamma^{-1}(Q,0)-\Gamma^{-1}(Q_{FF},0)$  [$10^{-5}$]", title="Massimo, vista larga")
    ax[1].set(xlim=(0.998, 1.03), ylim=(-70, 120), xlabel=r"$Q/Q_{FF}$", title="Zoom attorno a $Q_{FF}$")
    for a in ax[:2]:
        a.axvline(1, color="0.5", lw=0.8)
        a.axhline(0, color="0.5", lw=0.8)
    ax[2].set(xscale="log", yscale="log", xlim=(1e-7, 10), ylim=(1e-7, 3), xlabel=r"$\omega$", ylabel=r"$W(k_F, i\omega)$", title="La larghezza usata nella bolla")
    ax[2].legend(frameon=False, fontsize=8, loc="lower right", title="curva: cupola a Q*/Q_FF", title_fontsize=8)
    fig.suptitle("P = 0.20: dalla MSCT alla SCT", fontsize=12)
    fig.savefig("out/report_20261103/anello_msct.png", dpi=130)
    fig.savefig("out/report_20261103/anello_msct.pdf")
    print("scritto")
