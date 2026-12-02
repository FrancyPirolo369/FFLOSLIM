#!/usr/bin/env python3
"""DOS della slide 06 (pseudogap) con il gas non interagente alla stessa p come riferimento (richiesta di L. Pisani, 23 nov 2026):
N_sigma(omega)/N_0 dalle cache out/dos_tutto/dos_{up,dn}_tutto.npz (dos_dn_tutto.py), N_0 = 1/2 per spin;
libero 2D = scalino a -k_Fsigma^2 = -(1 +- p) (E_F = 1), tratteggiato dello stesso colore.
25 nov (P. Pieri): la down fino alle frequenze dove torna a N = 0.5 = N_0 (2% a 12-16 E_F), asse lineare fino a 20 E_F,
con lo zoom sulla buca a omega = 0 nel riquadro.
Uso (da X_FFLO_SLIM): python3 test/integration_audit/figura_dos_slide.py OUT.pdf   (scrive anche OUT.png)"""
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 6.4, "axes.labelsize": 6.8, "xtick.labelsize": 5.8, "ytick.labelsize": 5.8,
    "axes.linewidth": 0.7, "lines.solid_capstyle": "round"})
OUT = sys.argv[1]
RUN = [("P0p40_L6tM", 0.40, r"$p_c=0.40$"), ("P0p45_dfixg", 0.45, r"$p=0.45$"), ("P0p50_dfixg", 0.50, r"$p=0.50$"),
       ("P0p60_dfixg", 0.60, r"$p=0.60$"), ("P0p70_dfixpk", 0.70, r"$p=0.70$")]     # 25 nov: 0.70 con la bolla corretta (dfixpk it9, g 0.092) al posto della 0.75
PAL = ["#111111", "#1d4f91", "#1a8a8e", "#3fae5a", "#9ccc3c"]
N0 = 0.5
XLIM = {"up": (-2.0, 1.0), "dn": (-2.0, 20.0)}
TICK = {"up": 0.5, "dn": 5.0}
W, H = 1.97, 2.14
fig = plt.figure(figsize=(W, H))


def stile(ax, major=2.6, minor=1.3):
    ax.minorticks_on()
    ax.tick_params(direction="in", top=True, right=True, which="major", length=major, width=0.6, pad=1.5)
    ax.tick_params(direction="in", top=True, right=True, which="minor", length=minor, width=0.5)


def curve(ax, z, s, lw0=0.85, zoom=False):
    for (run, p, lab), col in zip(RUN, PAL):
        kf2 = 1 + s * p
        ax.plot([-5, -kf2, -kf2, 60], [0, 0, 1, 1], color=col, lw=0.45 if zoom else 0.55, ls=(0, (3, 1.6)), zorder=2)
        ax.plot(z["nu"], z[run] / N0, color=col, lw=1.2 * lw0 / 0.85 if p == 0.50 else lw0, zorder=3, label=lab)


for i, (spec, freccia, s) in enumerate((("up", r"\uparrow", +1), ("dn", r"\downarrow", -1))):
    z = np.load(f"out/dos_tutto/dos_{spec}_tutto.npz")
    d = fig.add_axes([0.36 / W, (1.15 - 0.90 * i) / H, 1.55 / W, (0.68 + 0.04 * i) / H])
    curve(d, z, s)
    d.axvline(0, color="#898781", lw=0.4, ls=":", zorder=1)
    d.set_xlim(*XLIM[spec])
    d.set_ylim(0, 1.30)
    d.xaxis.set_major_locator(mpl.ticker.MultipleLocator(TICK[spec]))
    d.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
    stile(d)
    d.set_ylabel(r"$N_{%s}(\omega)/N_0$" % freccia, labelpad=1)
    if i == 0:
        h_, l_ = d.get_legend_handles_labels()
    else:
        d.set_xlabel(r"$\omega/E_{\mathrm{F}}$", labelpad=0.5)
        d.text(0.97, 0.935, "dashed: non-interacting", transform=d.transAxes, fontsize=4.9, color="#555555", ha="right", va="top")
        z_in = d.inset_axes([0.46, 0.14, 0.51, 0.49])
        curve(z_in, z, s, lw0=0.7, zoom=True)
        z_in.axvline(0, color="#898781", lw=0.4, ls=":", zorder=1)
        z_in.set_xlim(-0.7, 0.5)
        z_in.set_ylim(0, 0.7)
        z_in.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
        z_in.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
        stile(z_in, 2.0, 1.0)
        z_in.tick_params(labelsize=4.8)
fig.legend(h_, l_, loc="upper center", bbox_to_anchor=((0.36 + 0.775) / W, 1.0), ncol=3, fontsize=5.4, handlelength=1.4,
           columnspacing=0.7, handletextpad=0.3, labelspacing=0.15, frameon=False)
fig.savefig(OUT, facecolor="white")
fig.savefig(OUT[:-4] + ".png", dpi=400, facecolor="white")
print(OUT)
