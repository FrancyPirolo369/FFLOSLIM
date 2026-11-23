#!/usr/bin/env python3
"""Forma di Pi(Q, 0) attorno a Q_FF, dove le due superfici di Fermi diventano tangenti, in 2D e in 3D.
2D libera: forma chiusa radiale.  3D libera e con W = a w^(2/3) (modello, Sigma locale): mini_3d.pi0.  2D SCT: riga salvata negli stati M<P>.
Ogni curva e' Pi - Pi(Q_FF) divisa per |Pi(0.97 Q_FF) - Pi(Q_FF)|: conta la forma, non l'ampiezza.
Uso (radice di SLIM, PYTHONPATH=test/integration_audit): python3 test/integration_audit/schede/forma_qff.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mini_3d import pi0

R = "out/report_20261103/mini_sct/"
OUT = R + "confronto/5_forma_qff"
X = np.concatenate((1 - np.geomspace(1e-4, 0.03, 60)[::-1], [1.0], 1 + np.geomspace(1e-4, 0.03, 60)))


def libera_2d(Q, ku, kd):
    b = Q * Q / 2 - (ku * ku + kd * kd)
    th = [np.geomspace(1e-11, np.pi, 40000), np.linspace(0, np.pi, 4001)]
    if Q > ku - kd:          # i due cerchi si tagliano: logaritmo integrabile all'angolo dell'intersezione
        x0 = (ku * ku - kd * kd) / (2 * Q)
        r2 = ku * ku - Q * x0 - Q * Q / 4
        if r2 > 0:
            t = np.arccos(np.clip(x0 / np.sqrt(r2), -1, 1))
            th += [t + np.geomspace(1e-12, np.pi - t, 12000), t - np.geomspace(1e-12, t, 12000)]
    th = np.unique(np.concatenate(th))
    th = th[(th >= 0) & (th <= np.pi)]
    c, s = np.cos(th), np.sin(th)
    ru = -Q / 2 * c + np.sqrt(np.maximum(ku * ku - (Q / 2 * s) ** 2, 0))
    rd = Q / 2 * c + np.sqrt(np.maximum(kd * kd - (Q / 2 * s) ** 2, 0))
    L = lambda r: np.log(np.maximum(np.abs(2 * r * r + b), 1e-300))
    return np.trapezoid(np.log(abs(b)) - L(ru) - L(rd), th) / np.pi / (8 * np.pi)


def norma(y):
    y = np.asarray(y, float) - y[X.size // 2]
    return y / abs(y[0])


def stato(tag):
    z = np.load(R + tag + ".npz")
    x, y = np.asarray(z["xs"]), np.asarray(z["p0"])
    o = np.argsort(x)
    u, i = np.unique(x[o], return_index=True)
    return norma(np.interp(X, u, y[o][i]))


def in_3d(x, W=None):
    mu, md = 1 + x, 1 - x
    qf = np.sqrt(mu) - np.sqrt(md)
    return norma([pi0(v * qf, mu, md, W=W, n=20000) for v in X])


P = 0.75
ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
due = {"free bubble": norma([libera_2d(v * (ku - kd), ku, kd) for v in X]), "SCT, P = .20": stato("M0.20"), "SCT, P = .75": stato("M0.75")}
tre = {"free bubble": in_3d(0.2), "$W = 0.1\\,\\omega^{2/3}$ (model)": in_3d(0.2, lambda w: 0.1 * w ** (2 / 3)), "$W = 0.5\\,\\omega^{2/3}$ (model)": in_3d(0.2, lambda w: 0.5 * w ** (2 / 3))}

INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
COL = ("#6b7280", "#2563a8", "#c8551b")
LS = ("--", "-", "-")
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 13, "axes.titlecolor": INK})
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5), layout="constrained", sharey=True)
for a, cur, tit in ((ax[0], due, "2D"), (ax[1], tre, "3D, x = 0.2")):
    for (nome, y), c, l in zip(cur.items(), COL, LS):
        a.plot(X, y, l, color=c, lw=2, label=nome)
    a.axvline(1, color=INK, lw=0.9, ls=":")
    a.axhline(0, color=INK, lw=0.7)
    a.set(xlim=(0.97, 1.03), ylim=(-1.1, 1.1), xlabel="$Q/Q_{FF}$", title=tit)
    a.grid(color=GRID, lw=0.7)
    a.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, loc="lower right")
ax[0].set_ylabel("$\\Pi(Q,0)-\\Pi(Q_{FF},0)$, scaled")
for e in ("png", "pdf"):
    fig.savefig(f"{OUT}.{e}", dpi=140)
print(OUT + ".png")
# Controllo della forma chiusa: Pi(0) analitico e riga Pi numerica
print(f"2D libera P = {P}: Pi(0) analitico {(-np.log(2) - 2 * np.log(P)) / (8 * np.pi):+.6f}, forma chiusa a Q piccolo {libera_2d(1e-4, ku, kd):+.6f}, a Q_FF {libera_2d(ku - kd, ku, kd):+.6f}")
