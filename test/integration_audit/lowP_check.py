#!/usr/bin/env python3
"""Bassa P con la ricetta Lambda 6 + soglia 30 + qff-or-zero (run P0pXX_L6tT, 3 nov): per ogni iterazione scaricata,
disco ReGamma^-1(Q, 0) della tabella contro l'esatto in Matsubara sulla STESSA cuba d'ingresso (exact_<run>_outNNN.npz,
NNN = iterazione - 1), e dove sta il massimo: deve stare a Q_FF (tangenza 2D), non oltre.
Uso (dalla radice di SLIM): python3 test/integration_audit/lowP_check.py P0p10_L6tT P0p20_L6tT ..."""
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

E = "out/report_20261103/exact"
OUT = "out/report_20261103/lowP_check.png"
gc = lambda v: -4.0 * np.pi * v - 0.5 * np.log(2.0)

runs = [r for r in sys.argv[1:] if glob.glob(f"out/cluster/{r}/iter*/pairbuild/pair/pair_gamma_table.npz")]
fig, axs = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 4.4), layout="constrained", squeeze=False)
for ax, run in zip(axs[0], runs):
    for tp in sorted(glob.glob(f"out/cluster/{run}/iter*/pairbuild/pair/pair_gamma_table.npz")):
        it = int(tp.split("/iter")[1][:3])
        t = np.load(tp, allow_pickle=True)
        mu_up, mu_dn = float(t["mu_up"]), float(t["mu_dn"])
        qff = np.sqrt(mu_up) - np.sqrt(mu_dn)
        qt, wt = np.asarray(t["q"]), np.asarray(t["omega"])
        rt = np.asarray(t["ReInvGamma"])[:, int(np.argmin(np.abs(wt)))]
        m = qt <= 1.25 * qff
        iff = int(np.argmin(np.abs(qt - qff)))
        imax = int(np.flatnonzero(m)[np.argmax(rt[m])])
        line = (f"== {run} it{it}: tabella g(Q_FF) {gc(rt[iff]):+.4f}, massimo a Q/Q_FF {qt[imax] / qff:.3f} "
                f"({1e5 * (rt[imax] - rt[iff]):+.2f}e-5 sopra Q_FF)")
        ax.plot(qt[m] / qff, 1e5 * (rt[m] - rt[iff]), ".-", ms=4, lw=1, label=f"tabella it{it}")
        ef = f"{E}/exact_{run}_out{it - 1:03d}.npz"
        if os.path.exists(ef):
            e = np.load(ef)
            qe, re_ = np.asarray(e["q"]), np.asarray(e["re_inv_exact"])
            ie = int(np.argmin(np.abs(qe - qff)))
            iem = int(np.argmax(re_))
            line += (f" | esatto stessa cuba g(Q_FF) {gc(re_[ie]):+.4f}, massimo a {qe[iem] / qff:.3f} "
                     f"({1e5 * (re_[iem] - re_[ie]):+.2f}e-5); tabella - esatto a Q_FF {1e5 * (rt[iff] - re_[ie]):+.2f}e-5")
            ax.plot(qe / qff, 1e5 * (re_ - re_[ie]), "o", mfc="none", color="black", ms=7,
                    label=f"esatto sulla cuba d'ingresso it{it}")
        print(line)
    ax.axvline(1.0, color="0.6", ls=":", lw=0.8)
    ax.axhline(0.0, color="0.85", lw=0.8)
    ax.set(xlabel=r"Q / Q$_{FF}$", title=f"{run}  (P = {(mu_up - mu_dn) / (mu_up + mu_dn):.2f})")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
axs[0, 0].set_ylabel(r"Re$\Gamma^{-1}$(Q,0) - Re$\Gamma^{-1}$(Q$_{FF}$,0)  [$10^{-5}$]")
fig.savefig(OUT, dpi=110)
print(OUT)
