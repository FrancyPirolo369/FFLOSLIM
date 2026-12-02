#!/usr/bin/env python3
"""Diagnostica dell'esplosione 0.97 m93z (26 ott), dalle funzioni salvate: seme (leonardo_seeds_dressed/P0p97_m93
it14), uscita it1 (iter001/next_cubes, col tuffo), uscita it2 (iter002/next_cubes, esplosa); Sigma calcolata davvero
sulle righe sparse (iterNNN/density/imsigma_down_checkpoint.npz); coppia spostata (iterNNN/density/proxy_pair_pinned.npz).
  1. energia "nuda vestita" del minoritario xi_k + ReS_dn(k, 0) - sigma0 contro k (sotto 0 = stati sotto Fermi: tasca),
     con le righe dove Sigma e' calcolata davvero (il resto e' interpolato in k) e la tangenza k = kF_up - Q*
  2. n_dn(k) = int_{w<0} A_dn: seme, it1, it2
  3. A_dn(k, w) dell'uscita it1 attorno alla tangenza (scala log)
  4. ImS_dn(k, w) a w piccoli sulle righe calcolate vicine alla tangenza (it1)
  5. peso della coppia a |W| < 0.05 contro Q (it1 e it2), con Q*
Uso (dalla radice di SLIM, sotto tetto di memoria): python3 test/integration_audit/sigma_eps_ir/diag_m93z.py"""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

R = "out/cluster/P0p97_m93z"
STATES = [("seme (m93 it14)", "out/leonardo_seeds_dressed/P0p97_m93/iter014/next_cubes", "0.55"),
          ("uscita it1", f"{R}/iter001/next_cubes", "#0072B2"), ("uscita it2 (esplosa)", f"{R}/iter002/next_cubes", "#D55E00")]
OUT = "out/report_20261026/dip_m93z"


def cube(d, spin):
    return np.load(glob.glob(os.path.join(d, f"A_komega_spin{spin}_iter*.npz"))[0])


def e0(c):
    """xi_k + ReS(k, 0) - sigma0 per ogni riga (ReS interpolata a w = 0 sulla griglia della riga)"""
    k, s0 = np.asarray(c["k"]), float(c["sigma0"])
    re0 = np.array([np.interp(0.0, w, r) for w, r in zip(c["w"], c["ReS"])])
    return k, k ** 2 / float(c["mass"]) - float(c["mu_dn"]) + re0 - s0


def nk(c):
    return np.array([np.trapezoid(np.where(w < 0, a, 0.0), w) for w, a in zip(c["w"], c["A"])])


os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(2, 3, figsize=(24, 13), layout="constrained")
pp = {it: np.load(f"{R}/iter{it:03d}/density/proxy_pair_pinned.npz") for it in (1, 2)}
ck = {it: np.load(f"{R}/iter{it:03d}/density/imsigma_down_checkpoint.npz") for it in (1, 2)}
c1 = cube(STATES[1][1], "down")
kfu = np.sqrt(float(c1["mu_up"]))
qs = float(pp[1]["pair_q_selected"])
tang = kfu - qs
print(f"0.97 m93z: kF_up {kfu:.4f}, kF_dn {np.sqrt(float(c1['mu_dn'])):.4f}, Q* {qs:.4f}, tangenza kF_up - Q* = {tang:.4f}")

# 1. energia del minoritario
a = ax[0, 0]
for lab, d, col in STATES:
    c = cube(d, "down")
    k, e = e0(c)
    a.plot(k, e, "-", color=col, lw=1.8, label=f"{lab}: sigma0 {float(c['sigma0']):+.2f}")
    m = (k > 0.4) & (k < 1.2)
    neg = k[m][e[m] < 0]
    print(f"  {lab:22s} sigma0 {float(c['sigma0']):+8.3f}; min di xi+ReS-s0 in [0.4,1.2] = {e[m].min():+.3f} a k = {k[m][np.argmin(e[m])]:.4f}; "
          f"sotto zero per k in [{neg.min():.3f}, {neg.max():.3f}]" if neg.size else f"  {lab:22s} sigma0 {float(c['sigma0']):+8.3f}; nessuna tasca in [0.4, 1.2]")
ks = np.asarray(ck[1]["k_sparse"])
k1, e1 = e0(c1)
a.plot(ks, np.interp(ks, k1, e1), "o", color="#0072B2", ms=8, mfc="white", mew=1.8, label="it1: righe dove Sigma e' calcolata")
a.axhline(0, color="0.3", lw=0.8)
a.axvline(tang, color="#009E73", lw=1.2, ls="--", label=f"tangenza kF_up - Q* = {tang:.3f}")
a.set(xlim=(0.3, 1.3), ylim=(-4, 3), xlabel="k", ylabel="xi_k + ReS_dn(k,0) - sigma0",
      title="energia del minoritario a w = 0: sotto lo zero = stati occupati (tasca)")
a.legend(frameon=False, fontsize=9.5, loc="lower left")
a.grid(alpha=0.3, lw=0.5)

# 2. n(k)
b = ax[0, 1]
for lab, d, col in STATES:
    c = cube(d, "down")
    b.semilogy(c["k"], np.maximum(nk(c), 1e-6), "-", color=col, lw=1.8, label=lab)
b.axvline(tang, color="#009E73", lw=1.2, ls="--")
b.set(xlim=(0, 2.5), ylim=(1e-4, 1.5), xlabel="k", ylabel="n_dn(k) = int_{w<0} A_dn",
      title="occupazione del minoritario: la tasca attorno alla tangenza")
b.legend(frameon=False, fontsize=10)
b.grid(alpha=0.3, which="both", lw=0.5)

# 3. A(k, w) it1
c = ax[0, 2]
k = np.asarray(c1["k"])
sel = np.flatnonzero((k > 0.5) & (k < 1.15))
wg = np.linspace(-3, 3, 601)
img = np.array([np.interp(wg, c1["w"][i], c1["A"][i]) for i in sel])
pm = c.pcolormesh(k[sel], wg, np.maximum(img.T, 1e-4), norm=LogNorm(1e-3, 1e2), cmap="viridis", shading="nearest")
fig.colorbar(pm, ax=c, label="A_dn")
c.axvline(tang, color="w", lw=1.0, ls="--")
c.axhline(0, color="w", lw=0.6)
c.set(xlabel="k", ylabel="w", title="A_dn(k, w) uscita it1 (linea tratteggiata = tangenza)")

# 4. ImS sulle righe calcolate
d = ax[1, 0]
w1, im1 = np.asarray(ck[1]["omega"]), np.asarray(ck[1]["im_sparse"])
near = np.argsort(np.abs(ks - tang))[:4]
for j, col in zip(sorted(near), ("#56B4E9", "#D55E00", "#0072B2", "#009E73")):
    m = np.abs(w1) < 2
    d.plot(w1[m], im1[j, m], "-o", ms=3, color=col, lw=1.4, label=f"riga k = {ks[j]:.4f} (k - tang {ks[j] - tang:+.4f})")
d.set_xscale("symlog", linthresh=1e-3)
d.set(xlabel="w", ylabel="ImS_dn(k, w)", title="Sigma calcolata davvero (it1) sulle righe piu' vicine alla tangenza")
d.legend(frameon=False, fontsize=10)
d.grid(alpha=0.3, lw=0.5)

# 5. peso della coppia
e = ax[1, 1]
for it, col in ((1, "#0072B2"), (2, "#D55E00")):
    q, w, A = pp[it]["q"], pp[it]["omega"], pp[it]["A_pair"]
    m = np.abs(w) < 0.05
    e.semilogy(q, np.maximum([np.trapezoid(np.abs(a[m]), w[m]) for a in A], 1e-12), "-", color=col, lw=1.6,
               label=f"it{it}: Q* = {float(pp[it]['pair_q_selected']):.3f}")
e.axvline(qs, color="0.4", ls=":")
e.set(xlim=(0, 3), xlabel="Q", ylabel="int_{|W|<0.05} |A_pair| dW", title="peso della coppia vicino a W = 0 (la coppia critica)")
e.legend(frameon=False, fontsize=10)
e.grid(alpha=0.3, which="both", lw=0.5)

# 6. riassunto numerico
f = ax[1, 2]
f.axis("off")
txt = []
for it in (1, 2):
    ln = [l for l in open(f"{R}/iter{it:03d}/density.log") if l.startswith("  tail") and "down" in l]
    txt.append(f"it{it}: " + (ln[-1].strip() if ln else "-"))
f.text(0, 1, "\n".join(txt), va="top", family="monospace", fontsize=10)
out = os.path.join(OUT, "diag_m93z.png")
fig.savefig(out, dpi=80)
print(out)
