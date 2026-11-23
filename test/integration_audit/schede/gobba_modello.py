#!/usr/bin/env python3
"""Modello minimo della gobba: gas libero piu' W = gamma w^alfa nella bolla, senza k e senza parte reale, a P fissa.
Pi(dq) = Pi_libera(dq) + A int_0^L dw Re[1/sqrt(dq + i b (w + W)) - 1/sqrt(dq + i b w)], con Pi_libera = -s dq a destra, -A (2/b) sqrt|dq| a sinistra."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True, "axes.linewidth": 0.8})
P, L = 0.20, 0.3
ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
vu, vd = 2 * ku, 2 * kd
v, Q = (vu + vd) / 2, ku - kd
b = 1 / vu + 1 / vd
A = (b / 2) / (4 * np.pi * v) * np.sqrt(2 * vu * vd / Q)
s = vu * vd / v ** 2 / (4 * np.pi * Q)
w = np.geomspace(1e-13, L, 5000)
qs = np.geomspace(1e-7, 0.5 * Q, 160)


def curva(g, a):
    Wv = g * w ** a
    f = lambda q: A * np.trapezoid((1 / np.sqrt(q + 1j * b * (w + Wv)) - 1 / np.sqrt(q + 1j * b * w)).real, w)
    y0 = f(0.0)
    return np.array([f(q) - y0 - s * q for q in qs])


gs = np.geomspace(1e-5, 30, 40)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
for a, c, m in ((2 / 3, "#0072B2", "o"), (0.5, "#D55E00", "s")):
    xx, hh = [], []
    for g in gs:
        y = curva(g, a)
        i = int(np.argmax(y))
        xx.append(1 + qs[i] / Q if y[i] > 0 else 1.0)
        hh.append(max(1e5 * y[i], 1e-3))
    xx, hh = np.array(xx), np.array(hh)
    j = int(np.argmax(xx))
    print(f"alfa {a:.2f}: Q* massimo {xx[j]:.4f} a gamma {gs[j]:.3g}; " + " ".join(f"g={gs[k]:.1e}:x={xx[k]:.4f},h={hh[k]:.1f}" for k in range(0, gs.size, 6)))
    ax[0].plot(gs, xx, color=c, marker=m, ms=3.5, lw=1.5, label=rf"$W=\gamma\,\omega^{{{a:.2f}}}$")
    ax[1].plot(gs, hh, color=c, marker=m, ms=3.5, lw=1.5, label=rf"$W=\gamma\,\omega^{{{a:.2f}}}$")
ax[0].axhline(1, color="0.5", lw=0.8)
ax[0].set(xscale="log", xlabel=r"$\gamma$: quanto sono larghe le linee", ylabel=r"$Q^*/Q_{FF}$", title="Il massimo: sale e poi torna a $Q_{FF}$")
ax[1].set(xscale="log", yscale="log", xlabel=r"$\gamma$", ylabel=r"cupola  [$10^{-5}$]", ylim=(1e-2, 3e3), title="L'altezza")
ax[0].legend(frameon=False); ax[1].legend(frameon=False)
fig.savefig("out/report_20261103/gobba_modello.png", dpi=130)
