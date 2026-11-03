#!/usr/bin/env python3
"""Dentro gli integrali degli stati finali ad alta P (27 ott): da dove viene g e perche' smette di crescere.
Catena: g <- ReG^-1(Q*,0) = -delta <- quanto e' legato il minoritario (sigma0_dn) <- sigma0_dn = ReSigma_dn(kF_dn, 0)
= KK di ImSigma_dn(kF_dn, w) (97% da 0 < w < mu_up, nota 21 ott) <- coppia a bassa energia A_pair(Q, 0 < W < mu_up)
(polo della molecola appena sopra zero) per buca del maggioritario.
Per ogni run (iterazione IT, default 8):
  1. polo della molecola: zero di ReG_s^-1(Q, W) = ReInvGamma - ReInvGamma(Q*,0) - delta piu' vicino a W = 0 (W > 0),
     posizione W_p(Q) e peso Z(Q) = 1/|dReG^-1/dW| (tabella pairbuild/pair/pair_gamma_table.npz)
  2. peso della coppia nella finestra 0 < W < mu_up per Q: int A_pair dW (density/proxy_pair_pinned.npz)
  3. ImSigma_dn(kF_dn, w) della cuba in uscita (riga piu' vicina a kF_dn) e accumulo di sigma0:
     C(x) = KK0 di ImSigma ristretta a w < x (all'infinito = ReSigma(kF,0) dalla sola finestra calcolata)
Uso (dalla radice di SLIM, sotto tetto di memoria): python3 test/integration_audit/dissect_highP.py [IT] RUN ..."""
import glob
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fflo.pair_gamma import kk_pv_linear_at

args = sys.argv[1:]
it = int(args[0]) if args and args[0].isdigit() else 8
runs = [a for a in args if not a.isdigit()] or ["P0p95_hp10drs", "P0p97_m67ys", "P0p98_m68ys"]
COLS = ["#0072B2", "#E69F00", "#D55E00", "#009E73", "#CC79A7"]
DELTA = 1e-6
plt.rcParams.update({"font.size": 11})
fig, ax = plt.subplots(2, 3, figsize=(22, 12), layout="constrained")
for r, (run, col) in enumerate(zip(runs, COLS)):
    d = os.path.join("out/cluster", run, f"iter{it:03d}")
    t = np.load(os.path.join(d, "pairbuild/pair/pair_gamma_table.npz"), allow_pickle=True)
    p = np.load(os.path.join(d, "density/proxy_pair_pinned.npz"))
    c = np.load(glob.glob(os.path.join(d, "next_cubes/A_komega_spindown_iter*.npz"))[0])
    q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
    i0 = int(np.argmin(np.abs(w)))
    mu_up, mu_dn = float(t["mu_up"]), float(t["mu_dn"])
    P = (mu_up - mu_dn) / (mu_up + mu_dn)
    qff = np.sqrt(mu_up) - np.sqrt(mu_dn)
    qs = float(p["pair_q_selected"])
    re = np.asarray(t["ReInvGamma"]) - (np.interp(qs, q, np.asarray(t["ReInvGamma"])[:, i0]) + DELTA)
    s0 = float(c["sigma0"])
    lab = f"P {P:.2f} ({run}, it{it}): sigma0 {s0:+.1f}"
    # 1. polo della molecola
    m = (w > 0) & (w < 6)
    qq, wp, zz = [], [], []
    for j in np.flatnonzero(q <= 2.5 * qff):
        y, x = re[j, m], w[m]
        idx = np.flatnonzero(np.sign(y[:-1]) * np.sign(y[1:]) < 0)
        if idx.size:
            k = idx[0]
            x0 = x[k] - y[k] * (x[k + 1] - x[k]) / (y[k + 1] - y[k])
            qq.append(q[j] / qff); wp.append(x0); zz.append(1.0 / abs((y[k + 1] - y[k]) / (x[k + 1] - x[k])))
    ax[0, 0].semilogy(qq, np.maximum(wp, 1e-7), "-o", color=col, ms=3, lw=1.5, label=lab)
    ax[0, 1].plot(qq, zz, "-o", color=col, ms=3, lw=1.5, label=f"P {P:.2f}")
    # 2. peso nella finestra 0 < W < mu_up
    qa, wa, A = np.asarray(p["q"]), np.asarray(p["omega"]), np.asarray(p["A_pair"])
    mw = (wa > 0) & (wa < mu_up)
    win = np.array([np.trapezoid(a[mw], wa[mw]) for a in A])
    ax[0, 2].semilogy(qa / qff, np.maximum(qa * win / (2 * np.pi), 1e-8), "-", color=col, lw=1.6,
                      label=f"P {P:.2f}: int Q dQ = {np.trapezoid(qa * win, qa) / (2 * np.pi):.3f}")
    # 3. ImSigma_dn(kF, w) e accumulo di sigma0
    k = np.asarray(c["k"])
    i = int(np.argmin(np.abs(k - np.sqrt(mu_dn))))
    wr, ims, res = np.asarray(c["w"][i]), np.asarray(c["ImS"][i]), np.asarray(c["ReS"][i])
    mm = (wr > -10) & (wr < 20)
    ax[1, 0].plot(wr[mm], ims[mm], "-", color=col, lw=1.5, label=f"P {P:.2f}, k = {k[i]:.3f}")
    xs = np.concatenate((-np.geomspace(10, 1e-4, 60), np.geomspace(1e-4, 600, 120)))
    cum = [float(np.asarray(kk_pv_linear_at(wr, np.where(wr < x, ims, 0.0), np.array([0.0]))).ravel()[0]) for x in xs]
    ax[1, 1].plot(xs, cum, "-", color=col, lw=1.8, label=f"P {P:.2f}: totale {cum[-1]:+.1f}, ReS(kF,0) {np.interp(0, wr, res):+.1f}")
    # 4. lo stesso diviso per mu_up + |sigma0| (scala molecolare): se la forma non cambia, sigma0 scala con E_B
    ax[1, 2].plot(xs / abs(mu_up + s0), np.array(cum) / abs(mu_up + s0), "-", color=col, lw=1.6, label=f"P {P:.2f}: |mu_up + s0| = {abs(mu_up + s0):.1f}")
    print(f"{run} it{it}: P {P:.2f} qff {qff:.3f} pin {qs / qff:.3f} qff sigma0 {s0:+.2f}; polo a Q=0: W {wp[0] if wp else np.nan:.2e} "
          f"peso {zz[0] if zz else np.nan:.1f}; finestra 0<W<mu_up int Q dQ {np.trapezoid(qa * win, qa) / (2 * np.pi):.3f}; "
          f"accumulo sigma0: fino a w=0 {np.interp(0, xs, cum):+.2f}, fino a mu_up {np.interp(mu_up, xs, cum):+.2f}, fino a 10 {np.interp(10, xs, cum):+.2f}, totale {cum[-1]:+.2f}")
ax[0, 0].set(xlabel="Q / qff", ylabel="W_p(Q)", title="polo della molecola: energia W_p(Q) (zero di ReG^-1 a W > 0)")
ax[0, 1].set(xlabel="Q / qff", ylabel="Z(Q) = 1/|dReG^-1/dW|", title="peso del polo della molecola")
ax[0, 2].set(xlabel="Q / qff", ylabel="Q int_0^mu_up A_pair dW / 2 pi", title="peso della coppia nella finestra che costruisce sigma0")
ax[1, 0].set(xlabel="w", ylabel="ImSigma_dn(kF_dn, w)", title="ImSigma del minoritario a kF_dn (cuba in uscita)")
ax[1, 1].set_xscale("symlog", linthresh=1e-3)
ax[1, 1].set(xlabel="x", ylabel="KK0 di ImSigma ristretta a w < x", title="come si accumula sigma0 lungo w")
ax[1, 2].set_xscale("symlog", linthresh=1e-3)
ax[1, 2].set(xlabel="x / |mu_up + sigma0|", ylabel="accumulo / |mu_up + sigma0|", title="stesso accumulo in scala molecolare")
for a in ax.ravel():
    a.grid(alpha=0.3, lw=0.5)
    a.legend(frameon=False, fontsize=9)
out = f"out/report_20261027/dissect_highP_it{it}.png"
fig.savefig(out, dpi=75)
print(out)
