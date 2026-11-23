"""Confronto completo fra due stati della stessa P (3 nov 2026: d1e6x it8 contro ricetta finale), per capire da dove viene
l'eccesso di densita'.  Riga 1, canale di coppia (tabella dell'iterazione, A_pair col pin di quell'iterazione):
  ReGamma_s^-1(Q, 0) = tabella - shift (0 = critico) | A_pair(Q, Omega) a Q_FF e 1.03 Q_FF |
  peso di coppia a Omega < 0, W(Q) = -int_{Omega<0} A_pair (alimenta l'occupazione sopra kF) | |ImGamma^-1(Q_FF, Omega)|
Righe 2-3, Sigma del minoritario e del maggioritario sulle cube d'uscita:
  ImSigma(kF, w) | ImSigma(2 kF, w) | ReSigma(kF, w) - sigma0 | -ImSigma(k, w = -5) in funzione di k.
Lanciare con: python3 test/integration_audit/schede/confronto_stati.py"""
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import comune  # noqa: F401  (porta nella radice di SLIM)

# ===== SCEGLI QUI =====
STATI = [("d1e6x it8", "out/cluster/P0p30_d1e6x", 8), ("ricetta finale it5", "out/cluster/P0p30_L6tT", 5)]
OUT = "out/report_20261103/confronto_stati_P030.png"
# da riga di comando: ETICHETTA1 RUN1 IT1 ETICHETTA2 RUN2 IT2 USCITA.png
if len(sys.argv) == 8:
    STATI = [(sys.argv[1], sys.argv[2], int(sys.argv[3])), (sys.argv[4], sys.argv[5], int(sys.argv[6]))]
    OUT = sys.argv[7]
W_OCC = -5.0          # omega della colonna 4 delle righe di Sigma
# ======================
COL = ["#0072B2", "#D55E00", "#009E73"]

fig, axs = plt.subplots(3, 4, figsize=(19, 12), layout="constrained")
for n, (lab, run, it) in enumerate(STATI):
    c = COL[n]
    t = np.load(f"{run}/iter{it:03d}/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
    pp = np.load(f"{run}/iter{it:03d}/density/proxy_pair_pinned.npz", allow_pickle=True)
    sh = float(pp["pair_shift"])
    qff = float(np.sqrt(t["mu_up"]) - np.sqrt(t["mu_dn"]))
    q, w = np.asarray(t["q"]), np.asarray(t["omega"])
    iw = int(np.argmin(np.abs(w)))
    m = (q > 0.8 * qff) & (q < 1.2 * qff)
    axs[0, 0].plot(q[m] / qff, 1e5 * (np.asarray(t["ReInvGamma"])[m, iw] - sh), color=c, lw=1.6,
                   label=f"{lab} (pin a {float(pp['pair_q_selected']) / qff:.3f} Q$_{{FF}}$)")
    qa, wa, A = np.asarray(pp["q"]), np.asarray(pp["omega"]), np.asarray(pp["A_pair"])
    for f, ls in ((1.0, "-"), (1.03, "--")):
        i = int(np.argmin(np.abs(qa - f * qff)))
        k = (wa < 0) & (wa > -30)
        axs[0, 1].loglog(-wa[k], np.abs(A[i, k]), ls, color=c, lw=1.3, label=f"{lab}, Q = {qa[i] / qff:.3f} Q$_{{FF}}$")
    neg = wa < 0
    W = np.array([-np.trapezoid(A[i, neg], wa[neg]) for i in range(qa.size)])
    sel = qa < 4.0
    axs[0, 2].plot(qa[sel] / qff, W[sel], ".-", color=c, lw=1.2, ms=3, label=lab)
    i = int(np.argmin(np.abs(q - qff)))
    wp = w > 0
    axs[0, 3].loglog(w[wp], np.abs(np.asarray(t["ImInvGamma"])[i, wp]), color=c, lw=1.4, label=f"{lab}, $\\Omega>0$")
    for r, sp in ((1, "down"), (2, "up")):
        cub = np.load(glob.glob(f"{run}/iter{it:03d}/next_cubes/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
        kk, W2, RS, IS, s0 = np.asarray(cub["k"]), np.asarray(cub["w"]), np.asarray(cub["ReS"]), np.asarray(cub["ImS"]), float(cub["sigma0"])
        kf = np.sqrt(float(cub["mu_up"] if sp == "up" else cub["mu_dn"]))
        for col, fk in ((0, 1.0), (1, 2.0)):
            j = int(np.argmin(np.abs(kk - fk * kf)))
            mm = np.abs(W2[j]) < 20
            axs[r, col].plot(W2[j][mm], IS[j][mm], color=c, lw=1.4, label=lab)
        j = int(np.argmin(np.abs(kk - kf)))
        mm = np.abs(W2[j]) < 20
        axs[r, 2].plot(W2[j][mm], RS[j][mm] - s0, color=c, lw=1.4, label=lab)
        occ = np.array([-np.interp(W_OCC, W2[i], IS[i]) for i in range(kk.size)])
        mk = kk < 8
        axs[r, 3].semilogy(kk[mk] / kf, np.maximum(occ[mk], 1e-6), color=c, lw=1.4, label=lab)

axs[0, 0].axhline(0, color="0.4", lw=0.8)
axs[0, 0].set(xlabel=r"Q / Q$_{FF}$", ylabel=r"Re$\Gamma^{-1}_s$(Q,0)  [$10^{-5}$]  (0 = critico)", title="disco attorno a Q$_{FF}$")
axs[0, 1].set(xlabel=r"$-\Omega$  ($\Omega$ < 0, lato occupato)", ylabel=r"$|A_{pair}$(Q, $\Omega$)$|$", title=r"spettro di coppia a $\Omega$ < 0")
axs[0, 2].set(xlabel=r"Q / Q$_{FF}$", ylabel=r"$W(Q) = -\int_{\Omega<0} A_{pair}\, d\Omega$", title=r"peso di coppia a $\Omega$ < 0")
axs[0, 3].set(xlabel=r"$\Omega$", ylabel=r"$|$Im$\Gamma^{-1}$(Q$_{FF}$, $\Omega$)$|$", title="smorzamento del modo critico")
for r, nome in ((1, "minoritario"), (2, "maggioritario")):
    axs[r, 0].set(xlabel=r"$\omega$", ylabel=r"Im$\Sigma$", title=f"{nome}: Im$\\Sigma$(k$_F$, $\\omega$)")
    axs[r, 1].set(xlabel=r"$\omega$", ylabel=r"Im$\Sigma$", title=f"{nome}: Im$\\Sigma$(2 k$_F$, $\\omega$)")
    axs[r, 2].set(xlabel=r"$\omega$", ylabel=r"Re$\Sigma - \sigma_0$", title=f"{nome}: Re$\\Sigma$(k$_F$, $\\omega$) $-\\ \\sigma_0$")
    axs[r, 3].set(xlabel=r"k / k$_F$", ylabel=rf"$-$Im$\Sigma$(k, $\omega$ = {W_OCC:g})",
                  title=f"{nome}: $-$Im$\\Sigma$(k, $\\omega$ = {W_OCC:g})")
for a in axs.ravel():
    a.grid(alpha=0.3)
    a.legend(frameon=False, fontsize=7.5)
fig.suptitle(f"{os.path.basename(STATI[0][1])} contro {os.path.basename(STATI[1][1])}: canale di coppia e Sigma")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=100)
print(OUT)
