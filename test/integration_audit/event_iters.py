#!/usr/bin/env python3
"""Iterazione per iterazione da quello che resta dopo la potatura (snap/iterNNN.npz, density/*): dove va il peso.
  (a) n_dn(k);  (b) peso minoritario accumulato in k rispetto all'iterazione di riferimento, in unita' di mu_dn/2;
  (c) disco ReG^-1(Q,0) - valore a Q=0 con il pin;  (d) A_pair usata da Sigma a Q = pin, Omega piccolo;
  (e) ImSigma_dn grezza del motore alla riga piu' vicina a kF_dn;  (f) tabella: contact, n_dn, sigma0 grezzo/mescolato.
Uso (radice di SLIM): python3 test/integration_audit/event_iters.py RUN IT_RIF IT1:IT2"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run, iref = sys.argv[1], int(sys.argv[2])
i1, i2 = (int(x) for x in sys.argv[3].split(":"))
D = os.path.join("out/cluster", run)
its = [i for i in range(i1, i2 + 1) if os.path.exists(os.path.join(D, "snap", f"iter{i:03d}.npz"))]
pre = [i for i in its if i <= iref]
post = [i for i in its if i > iref]
col = {i: plt.cm.Blues(0.35 + 0.6 * k / max(1, len(pre) - 1)) for k, i in enumerate(pre)}
col.update({i: plt.cm.Oranges(0.4 + 0.55 * k / max(1, len(post) - 1)) for k, i in enumerate(post)})


def snap(i):
    return np.load(os.path.join(D, "snap", f"iter{i:03d}.npz"), allow_pickle=True)


s0 = snap(its[0])
qff = float(s0["qff"])
# mu da density_results o dal log
dr0 = np.load(os.path.join(D, f"iter{its[-1]:03d}", "density", "density_results.npz"), allow_pickle=True)
log = open(os.path.join(D, "loop.log")).read()
mu_up = float(log.split("mu_up=")[1].split()[0]); mu_dn = float(log.split("mu_dn=")[1].split()[0])
kfu, kfd = np.sqrt(mu_up), np.sqrt(mu_dn)
plt.rcParams.update({"font.size": 10.5})
fig, ax = plt.subplots(2, 3, figsize=(23, 13), layout="constrained")
ref = snap(iref)
kr, nr = np.asarray(ref["k_dn"]), np.asarray(ref["n_dn"])
rows = []
for i in its:
    s = snap(i)
    k, n = np.asarray(s["k_dn"]), np.asarray(s["n_dn"])
    lw = 2.2 if i in (iref, iref + 1) else 1.2
    ax[0, 0].loglog(k, np.clip(n, 1e-9, None), "-", color=col[i], lw=lw, label=f"it{i}")
    dn = np.interp(kr, k, n) - nr
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (kr[1:] * dn[1:] + kr[:-1] * dn[:-1]) * np.diff(kr))))
    ax[0, 1].semilogx(kr, cum / (mu_dn / 2), "-", color=col[i], lw=lw, label=f"it{i} - it{iref}")
    q, re = np.asarray(s["q"]), np.asarray(s["ReInvGamma"])
    w = np.asarray(s["omega"])
    j0 = int(np.argmin(np.abs(w)))
    m = q <= 1.05 * qff
    ax[0, 2].plot(q[m] / qff, 1e5 * (re[m, j0] - np.interp(0, q, re[:, j0])), "-", color=col[i], lw=lw, label=f"it{i}, pin {float(s['q_selected']) / qff:.3f} qff")
    ax[0, 2].plot(float(s["q_selected"]) / qff, 1e5 * (np.interp(float(s["q_selected"]), q, re[:, j0]) - np.interp(0, q, re[:, j0])), "o", color=col[i], ms=7)
    pp = os.path.join(D, f"iter{i:03d}", "density", "proxy_pair_pinned.npz")
    if os.path.exists(pp):
        p = np.load(pp)
        qa, wa, A = np.asarray(p["q"]), np.asarray(p["omega"]), np.asarray(p["A_pair"])
        jq = int(np.argmin(np.abs(qa - float(p["pair_q_selected"]))))
        mw = (wa > -0.02) & (wa < 3.0)
        ax[1, 0].semilogy(wa[mw], np.clip(A[jq, mw], 1e-4, None), "-", color=col[i], lw=lw, label=f"it{i}, Q pin {qa[jq]:.4f}")
    cp = os.path.join(D, f"iter{i:03d}", "density", "imsigma_down_checkpoint.npz")
    if os.path.exists(cp):
        c = np.load(cp)
        ks = np.asarray(c["k_sparse"]); jk = int(np.argmin(np.abs(ks - kfd)))
        ax[1, 1].plot(np.asarray(c["omega"]), np.asarray(c["im_sparse"])[jk], "-", color=col[i], lw=lw, label=f"it{i}, k {ks[jk]:.3f}")
    df = os.path.join(D, f"iter{i:03d}", "density", "density_results.npz")
    if os.path.exists(df):
        z = np.load(df, allow_pickle=True)
        rows.append(f"it{i:2d}  C {float(s['pair_contact']):.4f}  n_dn/(mu/2) grezzo {float(z['alpha_1_density_down']) / (mu_dn / 2):.3f} "
                    f"mesc {float(z['alpha_0.4_density_down']) / (mu_dn / 2):.3f}  s0 grezzo {float(z['alpha_1_sigma0_down']):+8.2f} mesc {float(z['alpha_0.4_sigma0_down']):+8.2f}")
for a in (ax[0, 0], ax[0, 1]):
    for x, t in ((kfd, "kF_dn"), (kfu, "kF_up"), (kfu - qff, "kF_up-qff")):
        a.axvline(x, color="0.6", lw=0.8, ls="--"); a.text(x, a.get_ylim()[1] if a is ax[0, 0] else 0, t, fontsize=8.5, color="0.4", rotation=90, va="top")
ax[0, 0].set(xlabel="k", ylabel="n_dn(k)", ylim=(1e-7, 1.5), title=f"(a) n_dn(k)  (blu <= it{iref}, arancio dopo)")
ax[0, 1].set(xlabel="k", ylabel="int_0^k k' [n - n_rif] dk' / (mu_dn/2)", title=f"(b) dove sta il peso minoritario in piu' rispetto a it{iref}")
ax[0, 2].set(xlabel="Q / qff", ylabel="ReG^-1(Q,0) - valore a Q=0 [1e-5]", title="(c) disco e pin (punto)")
ax[1, 0].set(xlabel="Omega", ylabel="A_pair(Q pin, Omega)", title="(d) A_pair usata da Sigma al pin")
ax[1, 1].set_xscale("symlog", linthresh=1.0)
ax[1, 1].set(xlabel="w", ylabel="ImSigma_dn grezza", title="(e) ImSigma_dn del motore alla riga vicina a kF_dn")
for a in ax.ravel()[:-1]:
    a.grid(alpha=0.3, lw=0.5); a.legend(frameon=False, fontsize=8, ncol=2)
ax[1, 2].axis("off")
ax[1, 2].text(0, 1, f"{run}  mu {mu_up:.3f}/{mu_dn:.3f}  kF_dn {kfd:.3f}  qff {qff:.3f}\n\n" + "\n".join(rows), va="top", family="monospace", fontsize=9.5)
fig.suptitle(f"{run}: iterazioni {i1}-{i2} attorno a it{iref + 1}", fontsize=15)
out = f"out/report_20261030/event_{run}.png"
fig.savefig(out, dpi=62)
print(out); print("\n".join(rows))
