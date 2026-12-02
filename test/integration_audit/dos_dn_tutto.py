#!/usr/bin/env python3
"""N_dn(nu) o N_up(nu) (argomento dn|up, default dn) su tutto l'intervallo delle cube (k fino a 25, |nu| fino a 600 E_F): dove torna a 1/2 (gas libero) per nu > 0 e
come si spegne per nu < 0.  Stesse run e colori di dos_dn_largo.py.  Griglia: passo 0.002 per |nu| < 0.6, 0.01 fino a 6,
poi geometrica fino a 600.  Calcolo a blocchi di BLOCCO frequenze (picco ~0.5 GB); cache in out/dos_tutto/dos_<spin>_tutto.npz.
Lanciare sotto limite: systemd-run --user --scope -p MemoryMax=2G nice python3 test/integration_audit/dos_dn_tutto.py up
Uscita: out/dos_tutto/dos_<spin>_tutto.{pdf,png}"""
import glob
import os
import sys

sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
import matplotlib as mpl                                            # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from plot_dos import dos                                            # noqa: E402

SPEC = sys.argv[1] if len(sys.argv) > 1 else "dn"
SPIN = {"dn": "down", "up": "up"}[SPEC]
OUT = "out/dos_tutto"
os.makedirs(OUT, exist_ok=True)
RUN = [("P0p40_L6tM", r"$p_c=0.40$"), ("P0p45_dfixg", r"$p=0.45$"), ("P0p50_dfixg", r"$p=0.50$"),
       ("P0p60_dfixg", r"$p=0.60$"), ("P0p75_dfixg", r"$p=0.75$")]
PAL = ["#111111", "#1d4f91", "#1a8a8e", "#3fae5a", "#9ccc3c"]
KMAX = 25.0
lontano = np.geomspace(6.0, 600.0, 120)[1:]
NU = np.unique(np.concatenate([-lontano[::-1], np.arange(-6.0, -0.6, 0.01), np.arange(-0.6, 0.6 + 1e-9, 0.002),
                               np.arange(0.61, 6.0, 0.01), lontano]))
BLOCCO = 100
CACHE = f"{OUT}/dos_{SPEC}_tutto.npz"

if os.path.exists(CACHE):
    z = dict(np.load(CACHE))
else:
    z = {"nu": NU}
    for run, _ in RUN:
        f = sorted(glob.glob(f"out/cluster/{run}/iter*/next_cubes/A_komega_spin{SPIN}_iter*.npz"))[-1]
        out = np.empty_like(NU)
        for i in range(0, NU.size, BLOCCO):
            out[i:i + BLOCCO], mu, _ = dos(f, NU[i:i + BLOCCO], 0.002, 64, KMAX)
        z[run], z["mu_" + run] = out, mu
        print(f"{run}: {f.split('/')[-3]} fatto", flush=True)
    np.savez(CACHE, **z)

NU = z["nu"]
for run, _ in RUN:
    N = z[run]
    pos = NU > 0
    sopra = NU[pos][np.nonzero(N[pos] >= 0.49)[0]]
    print(f"{run}: N_{SPEC} >= 0.49 da nu = {sopra[0]:.1f}" if sopra.size else f"{run}: N_{SPEC} < 0.49 ovunque (max {N[pos].max():.3f})",
          f"| N a 10/30/100/300: " + " ".join(f"{np.interp(x, NU, N):.3f}" for x in (10, 30, 100, 300)),
          f"| int_(nu<0) N = {np.trapezoid(np.where(NU < 0, N, 0), NU):.4f} (libero {float(z['mu_' + run]) / 2:.4f})")

# ---------------------------------------------------------------- figura: tutto l'intervallo (symlog) + ritorno a 1/2 (lineare)
mpl.rcParams.update({"font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7, "axes.linewidth": 0.8, "font.family": "sans-serif",
                     "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "stixsans"})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=(1.45, 1)), layout="constrained")
for (run, lab), col in zip(RUN, PAL):
    lw = 1.3 if run.startswith("P0p50") else 0.9
    a.plot(NU, z[run], color=col, lw=lw, label=lab)
    b.plot(NU, z[run], color=col, lw=lw)
a.set_xscale("symlog", linthresh=1.0, linscale=1.2)
LIM = 100                               # stessi assi per le due specie; up: oltre ~150 righe in k rade e ImSigma quasi nulla (rumore)
a.set_xlim(-LIM, LIM)                   # oltre ~600 la cuba finisce (k <= 25)
a.set_xticks([-100, -10, -1, 0, 1, 10, 100])
a.set_xticklabels([r"$-10^2$", r"$-10$", r"$-1$", "0", "1", "10", r"$10^2$"])
b.set_xlim(-5, 40)
for ax in (a, b):
    ax.axvline(0, color="#898781", lw=0.5, ls=":")
    ax.axhline(0.5, color="#898781", lw=0.6, ls="--")
    ax.set_ylim(0, 0.56)
    ax.set_xlabel(r"$\omega/E_F$")
    ax.tick_params(direction="in", top=True, right=True, which="both")
b.minorticks_on()
a.set_ylabel(r"$N_\%sarrow(\omega)$" % SPIN)
a.text(0.97, 0.94, "free gas: 1/2", transform=a.transAxes, ha="right", va="top", fontsize=7, color="#555555")
a.legend(loc="center left", frameon=False, handlelength=1.6, bbox_to_anchor=(0.0, 0.62))
a.set_title("full range (symlog)", fontsize=7.5, loc="left")
b.set_title("return to the free value", fontsize=7.5, loc="left")
for e in ("pdf", "png"):
    fig.savefig(f"{OUT}/dos_{SPEC}_tutto.{e}", dpi=300)
print(f"{OUT}/dos_{SPEC}_tutto.png")
