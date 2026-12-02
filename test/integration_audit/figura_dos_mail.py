#!/usr/bin/env python3
"""N_up e N_dn(omega)/N_0 su tutto l'intervallo con il gas non interagente alla stessa p (25 nov 2026, allegato per L. Pisani):
righe = specie; sinistra asse asinh fino a +-50 E_F (niente spigoli del symlog; oltre ~65 E_F dente numerico della cuba),
destra lineare fino a 40 E_F.  Dati: out/dos_tutto/dos_{up,dn}_tutto.npz.  Uso (da X_FFLO_SLIM): figura_dos_mail.py OUT.pdf"""
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 8.5, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": 0.9, "legend.frameon": False})
RUN = [("P0p40_L6tM", 0.40, r"$p_c=0.40$"), ("P0p45_dfixg", 0.45, r"$p=0.45$"), ("P0p50_dfixg", 0.50, r"$p=0.50$"),
       ("P0p60_dfixg", 0.60, r"$p=0.60$"), ("P0p70_dfixpk", 0.70, r"$p=0.70$")]
PAL = ["#111111", "#1d4f91", "#1a8a8e", "#3fae5a", "#9ccc3c"]
fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.2), gridspec_kw=dict(width_ratios=(1.5, 1)), layout="constrained")
for i, (spec, freccia, s) in enumerate((("up", r"\uparrow", +1), ("dn", r"\downarrow", -1))):
    z = np.load(f"out/dos_tutto/dos_{spec}_tutto.npz")
    nu = z["nu"]
    for a in axs[i]:
        for (run, p, lab), col in zip(RUN, PAL):
            kf2 = 1 + s * p
            a.plot([-700, -kf2, -kf2, 700], [0, 0, 1, 1], color=col, lw=0.7, ls=(0, (4, 2)), zorder=2)
            a.plot(nu, z[run] / 0.5, color=col, lw=1.6 if p == 0.50 else 1.1, zorder=3, label=lab)
        a.axvline(0, color="#898781", lw=0.5, ls=":", zorder=1)
        a.set_ylim(0, 1.12)
        a.tick_params(direction="in", top=True, right=True, which="both")
    a, b = axs[i]
    a.set_xscale("asinh", linear_width=0.25)
    a.set_xlim(-50, 50)
    a.set_xticks([-30, -10, -3, -1, 0, 1, 3, 10, 30])
    a.set_xticklabels(["-30", "-10", "-3", "-1", "0", "1", "3", "10", "30"])
    a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    b.set_xlim(-5, 40)
    b.minorticks_on()
    a.set_ylabel(r"$N_{%s}(\omega)/N_0$" % freccia)
    for run, p, lab in RUN:
        N = z[run] / 0.5
        pos = nu > 0
        x98 = nu[pos][np.nonzero(N[pos] >= 0.98)[0][0]]
        occ = np.trapezoid(np.where(nu < 0, z[run], 0), nu) / ((1 + s * p) / 2)
        print(f"{spec} {run}: N/N0 >= 0.98 da {x98:.1f} E_F; peso occupato/libero {100 * occ:.1f}%; N(0)/N0 {np.interp(0, nu, N):.3f}; "
              f"minimo |nu|<0.05 {N[abs(nu) < 0.05].min():.3f}; N/N0 a 50: {np.interp(50, nu, N):.3f}")
for a in axs[1]:
    a.set_xlabel(r"$\omega/E_{\mathrm{F}}$")
axs[0, 0].legend(loc="upper left", bbox_to_anchor=(0.0, 0.93))
axs[1, 0].text(0.02, 0.93, "dashed: non-interacting gas", transform=axs[1, 0].transAxes, va="top", fontsize=8, color="#555555")
axs[0, 0].set_title("full range (asinh scale)", fontsize=9, loc="left")
axs[0, 1].set_title("return to the free value", fontsize=9, loc="left")
fig.savefig(sys.argv[1])
fig.savefig(sys.argv[1][:-4] + ".png", dpi=220)
