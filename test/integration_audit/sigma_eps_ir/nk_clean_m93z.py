#!/usr/bin/env python3
"""n_dn(k) della 0.97 m93z misurata bene (26 ott): seme, uscita it1, uscita it2.
A(k, w) = (1/pi) g / ((w - xi_k - (ReS - sigma0))^2 + g^2), g = |ImS| + eta, con ReS e ImS lineari in w sulla griglia
della riga (la stessa ricostruzione del motore).  "Grezza" = trapezio di A salvata sulla griglia della riga (come oggi);
"integrata bene" = la stessa A integrata su una griglia infittita attorno a ogni radice di w - xi - (ReS - sigma0) (nodi
adattati alla Lorentziana, larghezza g) e attorno a w = 0.  Stampa n_dn totale (grezza e integrata bene, int k dk n / 2 pi: x 2 pi = unita' di density.log) e la regola di somma.
Uso (dalla radice di SLIM, sotto tetto di memoria): python3 test/integration_audit/sigma_eps_ir/nk_clean_m93z.py"""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/cluster/P0p97_m93z"
STATES = [("seme (m93 it14)", "out/leonardo_seeds_dressed/P0p97_m93/iter014/next_cubes", "0.55"),
          ("uscita it1", f"{R}/iter001/next_cubes", "#0072B2"), ("uscita it2 (esplosa)", f"{R}/iter002/next_cubes", "#D55E00")]
OUT = "out/report_20261026/dip_m93z"


def clean_row(w, re, im, xi, s0, eta):
    f = w - xi - (re - s0)
    g = np.abs(im) + eta
    extra = [np.geomspace(1e-9, 1e-2, 200) * -1.0, np.geomspace(1e-9, 1e-2, 200)]
    for i in np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0):
        wc = w[i] - f[i] * (w[i + 1] - w[i]) / (f[i + 1] - f[i])
        slope = abs((f[i + 1] - f[i]) / (w[i + 1] - w[i]))
        gc = max(np.interp(wc, w, g) / max(slope, 1e-12), 1e-14)    # larghezza del picco in w
        span = max(200 * gc, 2 * (w[i + 1] - w[i]))
        u = np.linspace(-np.arctan(span / gc), np.arctan(span / gc), 2001)
        extra.append(wc + gc * np.tan(u))
    x = np.unique(np.clip(np.concatenate([w] + extra), w[0], w[-1]))
    fx = x - xi - (np.interp(x, w, re) - s0)
    gx = np.abs(np.interp(x, w, im)) + eta
    a = gx / np.pi / (fx * fx + gx * gx)
    neg = x <= 0
    return np.trapezoid(a[neg], x[neg]), np.trapezoid(a, x)


plt.rcParams.update({"font.size": 12})
fig, ax = plt.subplots(1, 2, figsize=(18, 6.6), layout="constrained")
for lab, d, col in STATES:
    c = np.load(glob.glob(os.path.join(d, "A_komega_spindown_iter*.npz"))[0])
    k, s0, eta, mu = np.asarray(c["k"]), float(c["sigma0"]), float(c["eta"]), float(c["mu_dn"])
    raw = np.array([np.trapezoid(np.where(w < 0, a, 0.0), w) for w, a in zip(c["w"], c["A"])])
    sraw = np.array([np.trapezoid(a, w) for w, a in zip(c["w"], c["A"])])
    cl = np.array([clean_row(w, r, s, kk ** 2 - mu, s0, eta) for w, r, s, kk in zip(c["w"], c["ReS"], c["ImS"], k)])
    ax[0].semilogy(k, np.maximum(raw, 1e-6), "-", color=col, lw=0.9, alpha=0.45)
    ax[0].semilogy(k, np.maximum(cl[:, 0], 1e-6), "-", color=col, lw=2.0, label=f"{lab}: integrata bene (sottile = grezza)")
    ax[1].plot(k, cl[:, 1], "-", color=col, lw=1.8, label=f"{lab}: integrata bene")
    ax[1].plot(k, sraw, ":", color=col, lw=1.2)
    m = k <= 8.0
    tot = lambda y: np.trapezoid(y[m] * k[m], k[m]) / (2 * np.pi)
    print(f"{lab:22s} n_dn fino a k=8: grezza {tot(raw):.5f}  integrata bene {tot(cl[:, 0]):.5f}; "
          f"regola di somma integrata bene: min {cl[m, 1].min():.4f} max {cl[m, 1].max():.4f}; grezza: max {sraw[m].max():.3f}")
ax[0].axvline(np.sqrt(0.03), color="0.4", ls=":", lw=1)
ax[0].set(xlim=(0, 2.0), ylim=(1e-4, 1.2), xlabel="k", ylabel="n_dn(k)",
          title="occupazione del minoritario: grezza (sottile) e integrata bene (spessa)")
ax[0].legend(frameon=False, fontsize=10)
ax[0].grid(alpha=0.3, which="both", lw=0.5)
ax[1].axhline(1.0, color="0.4", lw=0.8)
ax[1].set(xlim=(0, 2.0), ylim=(0.9, 1.25), xlabel="k", ylabel="int A_dn dw",
          title="regola di somma (deve fare 1): integrata bene (piena) e grezza (punti)")
ax[1].legend(frameon=False, fontsize=10)
ax[1].grid(alpha=0.3, lw=0.5)
out = os.path.join(OUT, "nk_clean_m93z.png")
fig.savefig(out, dpi=85)
print(out)
