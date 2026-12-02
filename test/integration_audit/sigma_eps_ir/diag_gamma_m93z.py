#!/usr/bin/env python3
"""La parte di coppia della 0.97 m93z (it1, it2 esplosa) contro la 0.98 m68y it3 (sana), dalle tabelle di produzione
(pairbuild/pair/pair_gamma_table.npz) e dalle coppie spostate usate da Sigma (density/proxy_pair_pinned.npz) (26 ott).
  1. forma del disco: ReG^-1(Q, 0) meno il suo massimo nel disco, contro Q/qff (fino a 3 qff)
  2. A_pair(Q, W) della m93z it1 vicino a W = 0 (scala log)
  3. peso delle coppie occupate per Q: Q int_{W<0} A_pair dW (da qui viene il contact)
  4. celle con ImG^-1 = 0 esatto a -1 < W < 0 (azzerate dalla guardia sul segno: buchi in A_pair), per riga Q
Uso (dalla radice di SLIM, sotto tetto di memoria): python3 test/integration_audit/sigma_eps_ir/diag_gamma_m93z.py"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

STATES = [("0.97 m93z it1", "out/cluster/P0p97_m93z/iter001", "#0072B2"),
          ("0.97 m93z it2 (esplosa)", "out/cluster/P0p97_m93z/iter002", "#D55E00"),
          ("0.98 m68y it3 (sana)", "out/cluster/P0p98_m68y/iter003", "#009E73")]
OUT = "out/report_20261026/dip_m93z"
plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(2, 2, figsize=(18, 12), layout="constrained")
for lab, d, col in STATES:
    t = np.load(os.path.join(d, "pairbuild/pair/pair_gamma_table.npz"), allow_pickle=True)
    pp = np.load(os.path.join(d, "density/proxy_pair_pinned.npz"))
    q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
    i0 = int(np.argmin(np.abs(w)))
    mu_up, mu_dn = float(t["mu_up"]), float(t["mu_dn"])
    qff = np.sqrt(mu_up) - np.sqrt(mu_dn)
    re0 = np.asarray(t["ReInvGamma"])[:, i0]
    disk = q <= qff * (1 + 1e-9)
    top = re0[disk].max()
    qs = float(pp["pair_q_selected"])
    m = q <= 3 * qff
    ax[0, 0].plot(q[m] / qff, 1e5 * (re0[m] - top), "-", color=col, lw=1.8, label=f"{lab}: pin Q* = {qs / qff:.2f} qff")
    # occupate per Q
    qa, wa, A = np.asarray(pp["q"]), np.asarray(pp["omega"]), np.asarray(pp["A_pair"])
    occ = np.array([np.trapezoid(a[wa < 0], wa[wa < 0]) for a in A])
    ax[1, 0].semilogy(qa / qff, np.maximum(np.abs(qa * occ), 1e-8), "-", color=col, lw=1.8, label=lab)
    # segno sbagliato
    iminv = np.asarray(t["ImInvGamma"])
    occw = (w < 0) & (w > -1.0)
    zero = np.mean(iminv[:, occw] == 0.0, axis=1)
    ax[1, 1].plot(q / qff, 100 * zero, "-", color=col, lw=1.6, label=lab)
    ins = [float(re0[np.argmin(np.abs(q - f * qff))] - top) * 1e5 for f in (0, 0.25, 0.5, 0.75, 1.0)]
    print(f"{lab:26s} qff {qff:.4f} pin {qs / qff:.3f} qff; forma del disco [1e-5] a Q = 0/0.25/0.5/0.75/1 qff: "
          + " ".join(f"{x:+.1f}" for x in ins) + f"; occupate totale int Q dQ {np.trapezoid(qa * occ, qa):+.4f}; "
          f"celle azzerate a -1 < W < 0: {100 * np.mean(zero):.2f}%; guardia: {t['im_inv_sign_guard_points'] if 'im_inv_sign_guard_points' in t.files else '-'}")
    if "it1" in lab:
        mq, mw = qa <= 3 * qff, (wa > -3) & (wa < 3)
        pm = ax[0, 1].pcolormesh(wa[mw], qa[mq] / qff, np.maximum(np.abs(A[np.ix_(mq, mw)]), 1e-4), norm=LogNorm(1e-3, 1e4),
                                 cmap="viridis", shading="nearest")
        fig.colorbar(pm, ax=ax[0, 1], label="|A_pair|")
        ax[0, 1].axhline(qs / qff, color="w", lw=0.8, ls="--")
        ax[0, 1].set(xlabel="W", ylabel="Q / qff", title=f"{lab}: A_pair(Q, W) (tratteggio = pin)")
ax[0, 0].axhline(0, color="0.4", lw=0.8)
ax[0, 0].axvline(1.0, color="0.6", lw=0.8, ls=":")
ax[0, 0].set(ylim=(-60, 10), xlabel="Q / qff", ylabel="ReG^-1(Q,0) - massimo nel disco [1e-5]", title="forma del disco e oltre")
ax[0, 0].legend(frameon=False, fontsize=10)
ax[0, 0].grid(alpha=0.3, lw=0.5)
ax[1, 0].set(xlim=(0, 3), xlabel="Q / qff", ylabel="|Q int_{W<0} A_pair dW|", title="coppie occupate per Q (il contact)")
ax[1, 0].legend(frameon=False, fontsize=10)
ax[1, 0].grid(alpha=0.3, which="both", lw=0.5)
ax[1, 1].set(xlim=(0, 3), xlabel="Q / qff", ylabel="% celle con ImG^-1 = 0 a -1 < W < 0",
             title="buchi in A_pair dalla guardia sul segno di ImG^-1, per riga Q")
ax[1, 1].legend(frameon=False, fontsize=10)
ax[1, 1].grid(alpha=0.3, lw=0.5)
out = os.path.join(OUT, "diag_gamma_m93z.png")
fig.savefig(out, dpi=80)
print(out)
