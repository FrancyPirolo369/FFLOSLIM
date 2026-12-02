"""N(omega) di maggioritario e minoritario a P = .10 e .40, run a pin sul massimo (L6tM): .10 it 2, .40 it 17.  Gas libero: 1/2 sopra il fondo banda.
A ricostruita con Dyson da Sigma su griglia in k 8 volte piu' fitta, allargata di GAMMA (test/plot_dos.py).
Lanciare con: python3 test/integration_audit/schede/dos_10_40.py"""
import glob
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import comune  # noqa: F401

sys.path.insert(0, "test")
from plot_dos import dos  # noqa: E402

RUN = ((0.10, "P0p10_L6tM", 2), (0.40, "P0p40_L6tM", 17))
# Massimo di ReGamma^-1 vicino a Q_FF nelle stesse run, dal quadro: Q*/Q_FF, ReGamma^-1(Q*,0) - ReGamma^-1(Q_FF,0) in 1e-5
MASSIMO = {0.10: (1.0205, 104.9), 0.40: (1.0335, 2.4)}
GAMMA = 0.02
GAMMA_ZOOM = 0.002
OUT = "out/report_20261103/dos_P010_P040"
UP, DN, INK, MUTED, GRID = "#2563a8", "#c8551b", "#1f2430", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 13, "axes.titlecolor": INK})
w = np.arange(-3.0, 3.0, 0.004)
wz = np.arange(-0.3, 0.3, 0.0005)
fig, ax = plt.subplots(2, 2, figsize=(13, 8.2), layout="constrained", sharey="row")
for j, (P, run, it) in enumerate(RUN):
    print(f"P {P} {run} it{it}")
    for sp, nome, c, l in (("up", "$N_\\uparrow$", UP, "-"), ("down", "$N_\\downarrow$", DN, "-")):
        cuba = glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{sp}_*.npz")[0]
        N, _, _ = dos(cuba, w, GAMMA, 8, 8.0)
        Nz, _, _ = dos(cuba, wz, GAMMA_ZOOM, 8, 8.0)
        ax[0, j].plot(w, N, l, color=c, lw=1.8, label=nome)
        ax[1, j].plot(wz, Nz, l, color=c, lw=1.8, label=nome)
        i0 = int(np.argmin(np.abs(wz)))
        print(f"  {sp}: N(0) {Nz[i0]:.4f}, N(-.05) {np.interp(-.05, wz, Nz):.4f}, N(+.05) {np.interp(.05, wz, Nz):.4f}, min vicino a 0 {Nz[np.abs(wz) < .1].min():.4f} a w {wz[np.abs(wz) < .1][int(np.argmin(Nz[np.abs(wz) < .1]))]:+.4f}", flush=True)
    for a in (ax[0, j], ax[1, j]):
        a.axhline(0.5, color=MUTED, lw=0.9, ls="--")
        a.axvline(0, color=INK, lw=0.7, ls=":")
        a.grid(color=GRID, lw=0.7)
        a.spines[["top", "right"]].set_visible(False)
    qf = np.sqrt(1 + P) - np.sqrt(1 - P)
    xq, dg = MASSIMO[P]
    ax[0, j].text(0.98, 0.66, f"$Q^*-Q_{{FF}}$ = {(xq - 1) * qf:.4f} $k_F^0$  ({100 * (xq - 1):.2f}%)\n"
                  f"$\\Gamma^{{-1}}(Q^*)-\\Gamma^{{-1}}(Q_{{FF}})$ = {dg:.1f}$\\times 10^{{-5}}$",
                  transform=ax[0, j].transAxes, ha="right", va="center", fontsize=10.5, color=INK, bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.35"), zorder=6)
    ax[0, j].set(xlim=(-3, 3), ylim=(0, None), xlabel="$\\omega/E_F^0$", title=f"P = {P:.2f}  ({run.split('_')[1]} it {it})")
    ax[1, j].set(xlim=(-0.3, 0.3), xlabel="$\\omega/E_F^0$", title=f"P = {P:.2f}, near the Fermi level")
ax[0, 0].set_ylabel(f"$N(\\omega)$, broadening {GAMMA}")
ax[1, 0].set_ylabel(f"$N(\\omega)$, broadening {GAMMA_ZOOM}")
ax[0, 0].legend(frameon=False, loc="upper left")
for e in ("png", "pdf"):
    fig.savefig(f"{OUT}.{e}", dpi=140)
print(OUT + ".png")
