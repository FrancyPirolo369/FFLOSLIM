#!/usr/bin/env python3
"""Figure degli integrandi della condizione di Thouless (da thouless_integrand.py).
  integrandi_tutti.png     : un pannello per P, I(p) vestito (pieno) e libero (tratteggio) contro p/kF_up,
                             righe verticali a kF_dn, kF_up e |Q* -+ kF_dn|
  integrandi_cumulata.png  : cumulata di I_vestito - I_libero normalizzata al suo valore finale (dove si accumula
                             la correzione del vestito), tutte le P sovrapposte
Uso (dalla radice di SLIM): python3 test/integration_audit/plot_thouless_integrand.py"""
import glob
import os

import numpy as np
import matplotlib.pyplot as plt

D = "out/report_20261102/integrandi"
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
rs = sorted((dict(np.load(f, allow_pickle=True)) for f in glob.glob(f"{D}/integrando_*.npz")), key=lambda r: float(r["P"]))
PMAX = 2.0                                    # asse in unita' di kF_up
nc = min(5, len(rs))
nb = int(np.ceil(len(rs) / nc))
fig, axs = plt.subplots(2 * nb, nc, figsize=(4.2 * nc, 3.1 * 2 * nb), layout="constrained", squeeze=False)
for i, r in enumerate(rs):
    ax, az = axs[2 * (i // nc), i % nc], axs[2 * (i // nc) + 1, i % nc]
    x = r["p"] / r["kfu"]
    m = x <= PMAX
    yn = r["I_num"][m]
    lo, hi = min(yn.min(), 0.0), yn.max()
    ax.plot(x[m], r["I_free"][m], "--", color="0.55", lw=1, label="libero")
    ax.plot(x[m], yn, color="#0072B2", lw=1.3, label="vestito")
    for v, ls in ((r["kfd"], ":"), (r["kfu"], ":"), (abs(r["Q"] - r["kfd"]), "-."), (r["Q"] + r["kfd"], "-.")):
        ax.axvline(v / r["kfu"], color="#D55E00", ls=ls, lw=0.8)
    ax.axhline(0, color="0.8", lw=0.6)
    ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.6 * (hi - lo))
    ax.set_title(f"P = {float(r['P']):.2f},  Q* = {float(r['Q'] / r['qff']):.3f} Q_FF", fontsize=10)
    ax.set_xlabel(r"p / k$_{F\uparrow}$")
    # zoom attorno a kF_up: x = (p - kF_up)/kF_up in scala simmetrica logaritmica
    xz = (r["p"] - r["kfu"]) / r["kfu"]
    mz = np.abs(xz) <= 0.3
    az.plot(xz[mz], r["I_free"][mz], "--", color="0.55", lw=1)
    az.plot(xz[mz], r["I_num"][mz], color="#0072B2", lw=1.3)
    for v in (r["kfd"], abs(r["Q"] - r["kfd"]), r["Q"] + r["kfd"]):
        az.axvline((v - r["kfu"]) / r["kfu"], color="#D55E00", ls="-.", lw=0.8)
    az.set_xscale("symlog", linthresh=1e-4)
    az.set_yscale("log")
    az.set_xlim(-0.3, 0.3)
    az.set_xlabel(r"(p - k$_{F\uparrow}$) / k$_{F\uparrow}$")
for j in range(len(rs), nb * nc):
    axs[2 * (j // nc), j % nc].set_visible(False)
    axs[2 * (j // nc) + 1, j % nc].set_visible(False)
axs[0, 0].set_ylabel("I(p)")
axs[1, 0].set_ylabel("I(p), zoom a kF_up")
axs[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Integrando della condizione di Thouless a Q*: righe pari intervallo intero, righe dispari zoom a kF_up "
             "(punteggiato kF_dn e kF_up, tratto-punto |Q* -+ kF_dn|)", fontsize=11)
fig.savefig(f"{D}/integrandi_tutti.png", dpi=110)

fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
cm = plt.get_cmap("viridis")
for i, r in enumerate(rs):
    x = r["p"] / r["kfu"]
    c = r["cum_diff"]
    ax.plot(x, c / c[-1], color=cm(i / max(1, len(rs) - 1)), label=f"P = {float(r['P']):.2f} (totale {c[-1]:+.4f})")
ax.set_xscale("log")
ax.set(xlim=(0.05, 12.0 / min(float(r["kfu"]) for r in rs)), xlabel=r"p / k$_{F\uparrow}$",
       ylabel="cumulata di (I vestito - I libero), normalizzata",
       title="Dove si accumula la correzione del vestito alla condizione di Thouless")
ax.axvline(1.0, color="0.7", lw=0.8)
ax.legend(frameon=False, fontsize=9)
ax.grid(alpha=0.3)
fig.savefig(f"{D}/integrandi_cumulata.png", dpi=110)
print(f"{D}/integrandi_tutti.png\n{D}/integrandi_cumulata.png")
