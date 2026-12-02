"""Dove sta lo smorzamento che fa la gobba oltre Q_FF (3 nov 2026): ImSigma(k ~ kF, w) dei due spin a |w| piccolo e i
picchi di quasiparticella A(k, w) vicino a kF che ne risultano.  Zona ombreggiata = |w| < 0.03, quella che il taglio
ImSigma * w^2/(w^2 + 0.03^2) spegne (e con lei la gobba).
Lanciare con: python3 test/integration_audit/schede/smorzamento_kf.py"""
import glob

import numpy as np
import matplotlib.pyplot as plt

import comune  # noqa: F401

CD = "out/cluster/P0p20_L6tT/iter004/next_cubes"
OUT = "out/report_20261103/imcut/smorzamento_kf_P020.png"
fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), layout="constrained")
for sp, nome, c in (("down", "minoritario", "#D55E00"), ("up", "maggioritario", "#0072B2")):
    cb = np.load(glob.glob(f"{CD}/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
    k, W, A, IS = np.asarray(cb["k"]), np.asarray(cb["w"]), np.asarray(cb["A"]), np.asarray(cb["ImS"])
    kf = np.sqrt(float(cb["mu_up"] if sp == "up" else cb["mu_dn"]))
    j = int(np.argmin(np.abs(k - kf)))
    wp = np.geomspace(1e-5, 1, 300)
    im = 0.5 * (np.abs(np.interp(wp, W[j], IS[j])) + np.abs(np.interp(-wp, W[j], IS[j])))
    axs[0].loglog(wp, im, color=c, lw=1.8, label=f"{nome}, k = k$_F$")
    ax = axs[1] if sp == "down" else axs[2]
    for f, ls in ((0.99, "-"), (1.01, "--"), (0.97, ":"), (1.03, "-.")):
        i = int(np.argmin(np.abs(k - f * kf)))
        m = np.abs(W[i]) < 0.08
        ax.plot(W[i][m], A[i][m], ls, color=c, lw=1.4, label=f"k = {k[i] / kf:.3f} k$_F$")
    ax.axvspan(-0.03, 0.03, color="0.85", zorder=0)
    ax.set(xlabel=r"$\omega$", ylabel=r"$A(k, \omega)$", title=f"{nome}: picchi di quasiparticella vicino a k$_F$")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.3)
axs[0].loglog(wp, 0.035 * (wp / 1e-3) ** (2 / 3) * 0.1, color="0.5", ls="--", lw=1, label=r"$\propto |\omega|^{2/3}$")
axs[0].axvspan(1e-5, 0.03, color="0.85", zorder=0)
axs[0].set(xlabel=r"$|\omega|$", ylabel=r"$|$Im$\Sigma(k_F, \omega)|$", title="smorzamento a k$_F$ (P = 0.20, L6tT it4)")
axs[0].legend(frameon=False, fontsize=9)
axs[0].grid(alpha=0.3, which="both")
fig.savefig(OUT, dpi=110)
print(OUT)
