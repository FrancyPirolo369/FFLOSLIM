#!/usr/bin/env python3
"""N_dn(nu) delle run in frequenze reali su un intervallo largo (-6..3 E_F), stesse run e colori della slide DOS
(figura_slide_sct.dos): p_c = 0.40 (P0p40_L6tM) e sweep a coupling fisso (dfixg 0.45/0.50/0.60/0.75), plot_dos.dos con
kref 64 e allargamento 0.002, ultima cuba di ogni run.
MEMORIA: plot_dos.dos costruisce matrici (k raffinati ~2e4) x (frequenze): si calcola a blocchi di BLOCCO frequenze
(~200 MB di picco) su una griglia fitta solo vicino a E_F; il risultato va in cache (dati/dos_dn_largo.npz) e il grafico
non ricalcola.  Lanciare sotto limite: systemd-run --user --scope -p MemoryMax=2G nice python3 ...
Uscita: out/figure_prl_20261120/slide/dos_dn_largo.{pdf,png}"""
import glob
import sys

sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
import matplotlib as mpl                                            # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from plot_dos import dos                                            # noqa: E402
import figura_prl as F                                              # noqa: E402

RUN = [("P0p40_L6tM", r"$p_c=0.40$"), ("P0p45_dfixg", r"$p=0.45$"), ("P0p50_dfixg", r"$p=0.50$"),
       ("P0p60_dfixg", r"$p=0.60$"), ("P0p75_dfixg", r"$p=0.75$")]
PAL = ["#111111", "#1d4f91", "#1a8a8e", "#3fae5a", "#9ccc3c"]
NU = np.unique(np.concatenate([np.arange(-6.0, -0.6, 0.01), np.arange(-0.6, 0.6 + 1e-9, 0.002), np.arange(0.61, 3.0 + 1e-9, 0.01)]))
BLOCCO = 200
CACHE = "out/figure_prl_20261120/dati/dos_dn_largo.npz"


def dos_a_blocchi(f):
    out = np.empty_like(NU)
    for i in range(0, NU.size, BLOCCO):
        out[i:i + BLOCCO], mu, _ = dos(f, NU[i:i + BLOCCO], 0.002, 64, 8.0)
    return out, mu


import os                                                           # noqa: E402
if os.path.exists(CACHE):
    z = dict(np.load(CACHE))
else:
    z = {}
    for run, _ in RUN:
        f = sorted(glob.glob(f"out/cluster/{run}/iter*/next_cubes/A_komega_spindown_iter*.npz"))[-1]
        z[run], z["mu_" + run] = dos_a_blocchi(f)
        print(f"{run}: {f.split('/')[-3]} fatto", flush=True)
    z["nu"] = NU
    np.savez(CACHE, **z)
mpl.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "axes.linewidth": 0.8})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=(1.6, 1), wspace=0.22),
                           layout="constrained")
NU = z["nu"]
for (run, lab), col in zip(RUN, PAL):
    N, mu = z[run], float(z["mu_" + run])
    w_occ = np.trapezoid(np.where(NU < 0, N, 0), NU)
    print(f"{run}: mu_dn {mu}  int_(nu<0) N_dn = {w_occ:.4f} (libero {mu/2:.4f})")
    for ax in (a, b):
        ax.plot(NU, N, color=col, lw=1.3 if run.startswith("P0p50") else 0.9, label=lab)
for ax, lim in ((a, (-6, 3)), (b, (-0.6, 0.6))):
    ax.axvline(0, color=F.GRIGIO, lw=0.5, ls=":")
    ax.axhline(0.5, color=F.GRIGIO, lw=0.5, ls=":")
    ax.set_xlim(*lim)
    ax.set_ylim(0, 0.56)
    ax.set_xlabel(r"$\omega/E_F$")
    ax.minorticks_on()
    ax.tick_params(direction="in", top=True, right=True, which="both")
a.set_ylabel(r"$N_\downarrow(\omega)$")
a.legend(loc="upper left", ncol=1, frameon=False, handlelength=1.6)
b.set_title("zoom", fontsize=7.5, loc="left")
for e in ("pdf", "png"):
    fig.savefig(f"out/figure_prl_20261120/slide/dos_dn_largo.{e}", dpi=300)
print("out/figure_prl_20261120/slide/dos_dn_largo.png")
