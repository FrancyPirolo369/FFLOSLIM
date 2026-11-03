#!/usr/bin/env python3
"""Verifica della soglia di sottrazione (--impi-sub-omega-min 30): disco ReGamma^-1(Q, 0) della tabella it1 delle run
"vs" contro la Thouless esatta in Matsubara (test/static_gamma.py) sulle stesse cube d'ingresso (seeds_warm/<run>).
Riporta forma (rispetto a Q = 0), livello a Q = 0 e g ai due candidati 2D (Q = 0, Q_FF) per tabella ed esatto.
Uso (dalla radice di SLIM): python3 test/integration_audit/verify_threshold.py"""
import os

import numpy as np
import matplotlib.pyplot as plt

RUNS = ["P0p30_vsrcvs", "P0p90_hp10drgtOvs", "P0p98_a99Lvs"]
E = "out/report_20261103/exact"
OUT = "out/report_20261103/verify_threshold.png"
gc = lambda v: -4.0 * np.pi * v - 0.5 * np.log(2.0)

fig, axs = plt.subplots(2, len(RUNS), figsize=(5.2 * len(RUNS), 8), layout="constrained", squeeze=False)
for j, run in enumerate(RUNS):
    t = np.load(f"out/cluster/{run}/iter001/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
    e = np.load(f"{E}/exact_{run}.npz")
    qff = float(e["qff"])
    qt, wt = np.asarray(t["q"]), np.asarray(t["omega"])
    rt = np.asarray(t["ReInvGamma"])[:, int(np.argmin(np.abs(wt)))]
    qe, re_ = np.asarray(e["q"]), np.asarray(e["re_inv_exact"])
    m = qt <= 1.25 * qff
    tab_at = np.interp(qe, qt, rt)
    shape_t, shape_e = 1e5 * (tab_at - tab_at[0]), 1e5 * (re_ - re_[0])
    P = (float(t["mu_up"]) - float(t["mu_dn"])) / (float(t["mu_up"]) + float(t["mu_dn"]))
    iz_t = int(np.flatnonzero(qt > 1e-9)[0]) if qt[0] < 1e-9 else 0      # come qff-or-zero: la Q > 0 piu' piccola
    iff_t = int(np.argmin(np.abs(qt - qff)))
    ie0, ieff = int(np.argmin(np.abs(qe))), int(np.argmin(np.abs(qe - qff)))
    win_t = "Q0" if rt[iz_t] >= rt[iff_t] else "QFF"
    win_e = "Q0" if re_[ie0] >= re_[ieff] else "QFF"
    print(f"== {run} P={P:.2f}: livello Q=0 tabella-esatto {1e5 * (tab_at[0] - re_[0]):+.2f}e-5; "
          f"forma max|tab-esatto| su Q<=1.2qff {np.max(np.abs(shape_t - shape_e)):.2f}e-5")
    print(f"   g(Q0): tab {gc(rt[iz_t]):+.4f} esatto {gc(re_[ie0]):+.4f} | g(QFF): tab {gc(rt[iff_t]):+.4f} esatto {gc(re_[ieff]):+.4f}"
          f" | gara Q0-QFF [1e-5]: tab {1e5 * (rt[iz_t] - rt[iff_t]):+.2f} esatto {1e5 * (re_[ie0] - re_[ieff]):+.2f}"
          f" | vince: tab {win_t}, esatto {win_e}")
    print("   Q/qff:      " + " ".join(f"{x:7.3f}" for x in qe / qff))
    print("   tab-esatto: " + " ".join(f"{x:+7.2f}" for x in shape_t - shape_e))
    a, b = axs[0, j], axs[1, j]
    a.plot(qt[m] / qff, 1e5 * (rt[m] - tab_at[0]), "-", color="#0072B2", lw=1.2, marker=".", ms=4, label="tabella it1 (soglia 30)")
    a.plot(qe / qff, shape_e, "o", color="black", mfc="none", ms=7, label="esatto (Matsubara)")
    b.plot(qe / qff, shape_t - shape_e, "o-", color="#D55E00", ms=5)
    for ax in (a, b):
        ax.axvline(1.0, color="0.7", lw=0.8, ls=":")
        ax.axhline(0, color="0.85", lw=0.8)
        ax.grid(alpha=0.3)
        ax.set_xlabel(r"Q / Q$_{FF}$")
    a.set_title(f"P = {P:.2f}  ({run})", fontsize=10)
    a.set_ylabel(r"Re$\Gamma^{-1}$(Q,0) - Re$\Gamma^{-1}$(0,0)  [$10^{-5}$]")
    b.set_ylabel(r"tabella - esatto (forma)  [$10^{-5}$]")
    b.axhspan(-1, 1, color="#009E73", alpha=0.1)
    a.legend(frameon=False, fontsize=8)
fig.suptitle("Verifica della soglia di sottrazione: disco della tabella contro l'esatto sulle stesse cube (banda verde = +-1e-5)")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=110)
print(OUT)
