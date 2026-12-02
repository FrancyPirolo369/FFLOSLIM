#!/usr/bin/env python3
"""Andamento di una run iterazione per iterazione (26 ott): g (tabella e, se c'e', Thouless esatta delle cube in uscita),
contact, sigma0_dn, banda della quasiparticella del minoritario E_qp(k), forma del disco ReG^-1(Q,0), n_dn(k).
Legge out/cluster/RUN/loop.log, iterNNN/pairbuild/pair/pair_gamma_table.npz, iterNNN/next_cubes, il seme (SEMEDIR) e gli
esatti out/report_20261026/exact_univoca/exact_RUN_itN.npz (potenza libera dai tagli 16/20/24).
Uso (dalla radice di SLIM, sotto tetto di memoria): python3 test/integration_audit/plot_run_trend.py RUN [SEMEDIR]"""
import glob
import os
import re
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

run = sys.argv[1]
seed_dir = sys.argv[2] if len(sys.argv) > 2 else None
d = os.path.join("out/cluster", run)
log = open(os.path.join(d, "loop.log")).read()
its = sorted(int(x) for x in re.findall(r"iter (\d+) PAIR:", log))
shift = {int(i): float(s) for i, s in re.findall(r"iter (\d+) PAIR: .*?shift=([-0-9.]+)", log)}
contact = {int(i): float(c) for i, c in re.findall(r"iter (\d+) PAIR: contact=([0-9.]+)", log)}
g_tab = {i: -4 * np.pi * shift[i] - np.log(2) / 2 for i in its}


def exact_g(path):
    e = np.load(path)
    L = [float(x) for x in e["lams"]]
    F = e["gamma0_inv"][:, None] + e["S_num"] - e["S_free"]
    i16, i20, i24 = (L.index(x) for x in (16.0, 20.0, 24.0))
    r = (F[0, i16] - F[0, i20]) / (F[0, i20] - F[0, i24])
    pw = brentq(lambda s: (16 ** -s - 20 ** -s) / (20 ** -s - 24 ** -s) - r, 0.2, 4.0)
    inf = F[:, i24] - (F[:, i20] - F[:, i24]) / (20 ** -pw - 24 ** -pw) * 24 ** -pw
    return -4 * np.pi * float(np.max(inf)) - np.log(2) / 2


g_ex = {i: exact_g(f) for i in its for f in [f"out/report_20261026/exact_univoca/exact_{run}_it{i}.npz"] if os.path.exists(f)}


def cube_dn(cdir):
    f = glob.glob(os.path.join(cdir, "A_komega_spindown_iter*.npz"))
    return np.load(f[0]) if f else None


def qp_band(c, kmax):
    k, s0, mu = np.asarray(c["k"]), float(c["sigma0"]), float(c["mu_dn"])
    ks, es = [], []
    for i in np.flatnonzero(k <= kmax):
        w, re_ = c["w"][i], c["ReS"][i] - s0
        f = w - (k[i] ** 2 - mu) - re_
        m = np.abs(w) < 0.5
        idx = np.flatnonzero(m[:-1] & m[1:] & (np.sign(f[:-1]) * np.sign(f[1:]) < 0))
        if idx.size:
            j = idx[np.argmin(np.abs(w[idx]))]
            ks.append(k[i])
            es.append(w[j] - f[j] * (w[j + 1] - w[j]) / (f[j + 1] - f[j]))
    return np.array(ks), np.array(es)


cubes = [("seme", cube_dn(seed_dir))] if seed_dir else []
cubes += [(f"it{i}", cube_dn(os.path.join(d, f"iter{i:03d}", "next_cubes"))) for i in its]
cubes = [(l, c) for l, c in cubes if c is not None]
cmap = plt.get_cmap("viridis")
cols = {l: ("0.55" if l == "seme" else cmap(0.15 + 0.75 * (n / max(1, len(cubes) - 1)))) for n, (l, _) in enumerate(cubes)}

plt.rcParams.update({"font.size": 11})
fig, ax = plt.subplots(2, 3, figsize=(22, 12), layout="constrained")
a = ax[0, 0]
a.plot(its, [g_tab[i] for i in its], "o-", color="#0072B2", lw=1.8, ms=7, label="g della tabella (pin)")
if g_ex:
    a.plot(sorted(g_ex), [g_ex[i] for i in sorted(g_ex)], "s", color="#D55E00", ms=9, mfc="white", mew=1.8,
           label="Thouless esatta della cuba in uscita")
a.set(xlabel="iterazione", ylabel="g", title=f"{run}: g per iterazione")
a.legend(frameon=False)
a.grid(alpha=0.3, lw=0.5)
b = ax[0, 1]
b.plot(its, [contact[i] for i in its], "o-", color="#009E73", lw=1.8, ms=7, label="contact")
b2 = [(l, float(c["sigma0"])) for l, c in cubes]
b.set(xlabel="iterazione", ylabel="contact", title="contact (verde) e sigma0_dn in uscita (scritto sui punti)")
for (l, s0), i in zip([x for x in b2 if x[0] != "seme"], its):
    b.annotate(f"s0 {s0:+.2f}", (i, contact[i]), textcoords="offset points", xytext=(4, 6), fontsize=9)
b.grid(alpha=0.3, lw=0.5)
c0 = cubes[-1][1]
kfu, kfd = np.sqrt(float(c0["mu_up"])), np.sqrt(float(c0["mu_dn"]))
e = ax[0, 2]
for l, c in cubes:
    ks, es = qp_band(c, min(1.5 * kfu, max(6 * kfd, 0.8)))
    e.plot(ks, es, "-", color=cols[l], lw=1.8, label=l)
e.axhline(0, color="0.3", lw=0.9)
e.axvline(kfd, color="0.6", ls=":")
e.set(xlabel="k", ylabel="E_qp(k)", title="banda della quasiparticella del minoritario (sotto zero = occupata)")
e.legend(frameon=False, fontsize=9)
e.grid(alpha=0.3, lw=0.5)
f = ax[1, 0]
for i in its:
    tp = os.path.join(d, f"iter{i:03d}", "pairbuild/pair/pair_gamma_table.npz")
    if not os.path.exists(tp):
        continue
    t = np.load(tp, allow_pickle=True)
    q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
    re0 = np.asarray(t["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
    qff = np.sqrt(float(t["mu_up"])) - np.sqrt(float(t["mu_dn"]))
    m = q <= 1.5 * qff
    f.plot(q[m] / qff, 1e5 * (re0[m] - re0[q <= qff * (1 + 1e-9)].max()), "-", color=cols[f"it{i}"], lw=1.6, marker="o", ms=2.5, label=f"it{i}")
f.axvline(1.0, color="0.7", ls=":")
f.set(ylim=(-60, 5), xlabel="Q / qff", ylabel="ReG^-1(Q,0) - massimo [1e-5]", title="forma del disco per iterazione")
f.legend(frameon=False, fontsize=9)
f.grid(alpha=0.3, lw=0.5)
h = ax[1, 1]
for l, c in cubes:
    k = np.asarray(c["k"])
    nk = np.array([np.trapezoid(np.where(w < 0, aa, 0.0), w) for w, aa in zip(c["w"], c["A"])])
    h.semilogy(k, np.maximum(nk, 1e-6), "-", color=cols[l], lw=1.4, label=l)
h.axvline(kfd, color="0.6", ls=":")
h.set(xlim=(0, 2.5), ylim=(1e-4, 0.2), xlabel="k", ylabel="n_dn(k) (misura grezza)", title="occupazione del minoritario")
h.legend(frameon=False, fontsize=9)
h.grid(alpha=0.3, which="both", lw=0.5)
ax[1, 2].axis("off")
txt = [f"{run}", "it   g tabella   g esatto   contact"] + [
    f"{i:2d}   {g_tab[i]:.4f}      {g_ex[i]:.4f}" if i in g_ex else f"{i:2d}   {g_tab[i]:.4f}        -    " for i in its]
txt = [t + (f"   {contact[i]:.3f}" if n >= 2 and (i := its[n - 2]) in contact else "") for n, t in enumerate(txt)]
ax[1, 2].text(0, 1, "\n".join(txt), va="top", family="monospace", fontsize=12)
out = f"out/report_20261026/trend_{run}.png"
fig.savefig(out, dpi=75)
print(out, {i: round(v, 4) for i, v in g_ex.items()})
