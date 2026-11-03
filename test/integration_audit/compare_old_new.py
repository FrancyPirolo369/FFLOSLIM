#!/usr/bin/env python3
"""Prima e dopo le cure del 27-28 ott (blocco di nodi alla soglia vestita + coda 2D di Sigma), funzione per funzione.
Confronta l'iterazione IT_OLD della run vecchia con l'iterazione IT_NEW della run corretta (*gt), stessa P:
  (a) disco ReG^-1(Q,0) - valore a Q=0: tabelle vecchia e nuova, e Thouless esatta delle cube in ingresso a ciascuna
      (out/report_20261027/exact o out/report_20261028/exact, calcolata se manca con test/static_gamma.py);
  (b) ImPi numerica a Q = 0 attorno alla soglia vestita, con i nodi;
  (c) ReG_s^-1(Q, Omega) a Q = 0 e qff su tutta la finestra;
  (d) A_pair usata da Sigma (proxy_pair_pinned) a Q = 0, 0.5 qff, qff;
  (e) ImSigma_dn(kF_dn, w) su tutta la finestra (coda oltre 400);  (f) ReSigma_dn(kF_dn, w) - sigma0;
  (g) A_dn(k, w) a kF_dn, 1, 3;  (h) n_dn(k) e n_up(k);  (i) tabella: g, pin, contact, sigma0 grezzo e mescolato.
Uso (radice di SLIM): python3 test/integration_audit/compare_old_new.py RUN_OLD IT_OLD RUN_NEW IT_NEW"""
import glob
import os
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

ro, io, rn, inn = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
CO, CN, CE = "#E69F00", "#0072B2", "0.25"


def d(run, it, *p):
    return os.path.join("out/cluster", run, f"iter{it:03d}", *p)


def exact(run, it):
    """Thouless esatta delle cube in ingresso alla tabella it (cioe' next_cubes di it-1)."""
    for base in ("out/report_20261027/exact", "out/report_20261028/exact"):
        f = os.path.join(base, f"exact_{run}_it{it - 1}.npz")
        if os.path.exists(f):
            break
    else:
        if not glob.glob(d(run, it - 1, "next_cubes", "A_komega_spin*_iter*.npz")):
            return None, None                                   # cube in ingresso non scaricate: niente esatto
        os.makedirs("out/report_20261028/exact", exist_ok=True)
        subprocess.run([sys.executable, "test/static_gamma.py", "run", d(run, it - 1, "next_cubes"), "--qfracs",
                        "0:0.1:0.25:0.5:0.75:1", "--lams", "12:16:20:24", "--save", f], check=False,
                       stdout=open(f.replace(".npz", ".log"), "w"), stderr=subprocess.STDOUT)
    e = np.load(f)
    L = [float(x) for x in e["lams"]]
    qe = np.asarray(e["q"] if "q" in e.files else e["Q"]).ravel()
    F = e["gamma0_inv"][:, None] + e["S_num"] - e["S_free"]
    i16, i20, i24 = (L.index(x) for x in (16.0, 20.0, 24.0))
    r = (F[0, i16] - F[0, i20]) / (F[0, i20] - F[0, i24])
    pw = brentq(lambda s: (16 ** -s - 20 ** -s) / (20 ** -s - 24 ** -s) - r, 0.2, 4.0)
    return qe, F[:, i24] - (F[:, i20] - F[:, i24]) / (20 ** -pw - 24 ** -pw) * 24 ** -pw


def load(run, it):
    t = np.load(d(run, it, "pairbuild/pair/pair_gamma_table.npz"), allow_pickle=True)
    p = np.load(d(run, it, "density/proxy_pair_pinned.npz"))
    dr = np.load(d(run, it, "density/density_results.npz"), allow_pickle=True)
    cd = np.load(glob.glob(d(run, it, "next_cubes", "A_komega_spindown_iter*.npz"))[0])
    cu = np.load(glob.glob(d(run, it, "next_cubes", "A_komega_spinup_iter*.npz"))[0])
    return t, p, dr, cd, cu


T = {"vecchia": (ro, io, *load(ro, io)), "nuova": (rn, inn, *load(rn, inn))}
t0 = T["vecchia"][2]
mu_up, mu_dn = float(t0["mu_up"]), float(t0["mu_dn"])
qff = np.sqrt(mu_up) - np.sqrt(mu_dn)
P = (mu_up - mu_dn) / (mu_up + mu_dn)
plt.rcParams.update({"font.size": 10.5})
fig, ax = plt.subplots(3, 3, figsize=(23, 18), layout="constrained")
rows = []
for lab, col in (("vecchia", CO), ("nuova", CN)):
    run, it, t, p, dr, cd, cu = T[lab]
    q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
    i0 = int(np.argmin(np.abs(w)))
    re, im = np.asarray(t["ReInvGamma"]), np.asarray(t["ImInvGamma"])
    s = float(np.interp(float(p["pair_q_selected"]), q, re[:, i0]))
    g = -4 * np.pi * s - np.log(2) / 2
    qe, inf = exact(run, it)
    ge = -4 * np.pi * inf[qe <= qff * 1.0001].max() - np.log(2) / 2 if qe is not None else np.nan
    # (a) disco
    m = q <= 1.2 * qff
    ax[0, 0].plot(q[m] / qff, 1e5 * (re[m, i0] - np.interp(0, q, re[:, i0])), "-", color=col, lw=1.6, label=f"{lab}: tabella it{it}")
    if qe is not None:
        tab_e = np.interp(qe, q, re[:, i0])
        ax[0, 0].plot(qe / qff, 1e5 * (inf - inf[0]), "s--", color=col, ms=8, mfc="white", mew=1.8, lw=0.8,
                      label=f"{lab}: esatto delle cube in ingresso (scarto max {1e5 * np.max(np.abs((tab_e - tab_e[0]) - (inf - inf[0]))):.1f}e-5)")
    # (b) gradino
    s0in = float(t["sigma0_dn_used"])
    wd = abs(s0in) + 4
    mm = (w > wd - 12) & (w < wd + 12)
    ax[0, 1].plot(w[mm] - wd, np.asarray(t["ImPiNum"])[0, mm], "-o", color=col, ms=3, lw=1.2, label=f"{lab}: soglia ~{wd:.0f}")
    # (c) ReG_s^-1 su tutta la finestra
    mw = (w > -30) & (w < 420)
    for x, ls in ((0.0, "-"), (1.0, ":")):
        j = int(np.argmin(np.abs(q - x * qff)))
        ax[0, 2].plot(w[mw], re[j, mw] - s, ls, color=col, lw=1.3, label=f"{lab}, Q = {x:g} qff")
    # (d) A_pair usata da Sigma
    qa, wa, A = np.asarray(p["q"]), np.asarray(p["omega"]), np.asarray(p["A_pair"])
    for x, ls in ((0.0, "-"), (0.5, "--"), (1.0, ":")):
        j = int(np.argmin(np.abs(qa - x * qff)))
        mwa = (wa > -5) & (wa < 420)
        ax[1, 0].semilogy(wa[mwa], np.clip(A[j, mwa], 1e-6, None), ls, color=col, lw=1.2, label=f"{lab}, Q = {x:g} qff")
    # (e)-(f) Sigma del minoritario a kF_dn
    k = np.asarray(cd["k"])
    i = int(np.argmin(np.abs(k - np.sqrt(mu_dn))))
    wr, ims, res = np.asarray(cd["w"][i]), np.asarray(cd["ImS"][i]), np.asarray(cd["ReS"][i])
    ax[1, 1].plot(wr, ims, "-", color=col, lw=1.3, label=f"{lab}: sigma0 {float(cd['sigma0']):+.2f}")
    ax[1, 2].plot(wr, res - float(cd["sigma0"]), "-", color=col, lw=1.3, label=lab)
    # (g) A_dn(k, w)
    for kk, ls in ((np.sqrt(mu_dn), "-"), (1.0, "--"), (3.0, ":")):
        j = int(np.argmin(np.abs(k - kk)))
        ax[2, 0].semilogy(cd["w"][j], np.clip(cd["A"][j], 1e-7, None), ls, color=col, lw=1.1, label=f"{lab}, k = {k[j]:.2f}")
    # (h) n(k)
    for c_, ls, nm in ((cd, "-", "dn"), (cu, ":", "up")):
        kk = np.asarray(c_["k"])
        nk = np.array([np.trapezoid(np.where(ww < 0, aa, 0.0), ww) for ww, aa in zip(c_["w"], c_["A"])])
        ax[2, 1].loglog(kk, np.clip(nk, 1e-8, None), ls, color=col, lw=1.3, label=f"{lab}: n_{nm}(k)")
    rows.append(f"{lab}: {run} it{it}\n   g {g:.4f}  (esatto {ge:.4f})   pin Q/qff {float(p['pair_q_selected']) / qff:.3f}\n"
                f"   contact {float(dr['alpha_0.4_contact_down']):.4f}\n   sigma0: ingresso {s0in:+.2f}, grezzo "
                f"{float(dr['alpha_1_sigma0_down']):+.2f}, mescolato {float(dr['alpha_0.4_sigma0_down']):+.2f}")
ax[0, 0].set(xlabel="Q / qff", ylabel="ReG^-1(Q,0) - valore a Q=0 [1e-5]", title="(a) forma del disco: tabella contro esatto")
ax[0, 1].set(xlabel="Omega - (|sigma0| + 4)", ylabel="ImPi numerica, Q = 0", title="(b) gradino del continuo vestito: nodi (punti)")
ax[0, 2].set_yscale("symlog", linthresh=1e-4)
ax[0, 2].set(xlabel="Omega", ylabel="ReG_s^-1", title="(c) ReGamma^-1 - s a Q = 0 e qff")
ax[1, 0].set(xlabel="Omega", ylabel="A_pair", ylim=(1e-5, 1e4), title="(d) peso di coppia usato da Sigma")
ax[1, 1].set_yscale("symlog", linthresh=0.1)
ax[1, 1].set(xlabel="w", ylabel="ImSigma_dn(kF_dn, w)", title="(e) ImSigma del minoritario a kF_dn: coda oltre 400")
ax[1, 1].axvspan(396, 640, color="0.9")
ax[1, 2].set(xlabel="w", ylabel="ReSigma - sigma0", title="(f) ReSigma del minoritario a kF_dn")
ax[2, 0].set(xlabel="w", ylabel="A_dn(k, w)", xlim=(-30, 200), ylim=(1e-6, 1e3), title="(g) funzione spettrale del minoritario")
ax[2, 1].set(xlabel="k", ylabel="n(k)", ylim=(1e-7, 1.5), title="(h) occupazioni")
for a in ax.ravel()[:-1]:
    a.grid(alpha=0.3, lw=0.5)
    a.legend(frameon=False, fontsize=8.5)
ax[2, 2].axis("off")
ax[2, 2].text(0, 1, f"P {P:.2f}\n\n" + "\n\n".join(rows), va="top", family="monospace", fontsize=10, wrap=True)
fig.suptitle(f"P {P:.2f}: prima ({ro} it{io}) e dopo le cure ({rn} it{inn})", fontsize=15)
os.makedirs("out/report_20261028", exist_ok=True)
out = f"out/report_20261028/old_new_P{P:.2f}.png"
fig.savefig(out, dpi=65)
print(out)
print("\n".join(rows))
