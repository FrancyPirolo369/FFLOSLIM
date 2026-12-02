#!/usr/bin/env python3
"""Plot the audited g=-1.5 series and the local three-point square-root fits."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/integration_audit/audit_gm150_20261127"
states = json.loads((OUT / "states.json").read_text())
fits = {f["spin"]: f for f in json.loads((OUT / "z_sqrt_fits.json").read_text()) if f["n"] == 3}
P = np.array([s["P"] for s in states])
status = np.array([s["status"] for s in states])
colors = {"up": "#0072B2", "dn": "#D55E00"}
markers = {"up": "o", "dn": "s"}
labels = {"up": r"$Z_\uparrow$", "dn": r"$Z_\downarrow$"}

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "savefig.facecolor": "white", "font.family": "DejaVu Sans",
})
fig, (overview, zoom) = plt.subplots(1, 2, figsize=(12, 5.8))
fig.subplots_adjust(left=.075, right=.98, bottom=.23, top=.81, wspace=.23)
fig.suptitle(r"Peso quasiparticellare $Z$ contro polarizzazione $P$ — $g=-1.5$", y=.96, fontsize=17)
fig.text(.5, .885, r"Valori Matsubara sul plateau a bassa frequenza ($\omega=10^{-6}$)",
         ha="center", fontsize=11, color="#555555")

for ax in (overview, zoom):
    selected = np.ones(P.size, dtype=bool) if ax is overview else P <= .35
    for spin in ("up", "dn"):
        z = np.array([s["Z_" + spin][2] for s in states])
        ax.plot(P[selected], z[selected], color=colors[spin], lw=1, alpha=.4, zorder=1)
        for value in ("VERIFICATO", "VERIFICATO_FS", "NON_VERIFICATO"):
            mask = selected & (status == value)
            if not mask.any():
                continue
            ax.plot(P[mask], z[mask], ls="none", marker=markers[spin], ms=7,
                    color=colors[spin], markeredgewidth=1.35,
                    markerfacecolor=colors[spin] if value == "VERIFICATO" else "white",
                    zorder=4)
            if value == "NON_VERIFICATO":
                ax.plot(P[mask], z[mask], ls="none", marker="x", ms=5,
                        color=colors[spin], markeredgewidth=1.2, zorder=5)
    ax.set(xlabel=r"Polarizzazione $P$", ylabel=r"$Z$", ylim=(0, 1.01))
    ax.grid(alpha=.2, lw=.7)

overview.set(xlim=(.17, .93), title="Serie completa")
overview.set_xticks(np.arange(.2, 1, .1))
overview.legend(handles=[Line2D([], [], ls="none", marker=markers[s], color=colors[s],
                               ms=7, label=labels[s]) for s in ("up", "dn")],
                loc="lower right", frameon=False)

zoom.set(xlim=(.19, .357), title="Primi punti e confronto con la radice")
zoom.set_xticks([.20, .22, .25, .30, .35])
for spin, f in fits.items():
    xp = np.linspace(f["P0"], .25, 250)
    zoom.plot(xp, f["A"] * np.sqrt(xp - f["P0"]), "--", color=colors[spin], lw=1.8, zorder=2)
    xp = np.linspace(.25, .35, 180)
    zoom.plot(xp, f["A"] * np.sqrt(xp - f["P0"]), ":", color=colors[spin], lw=1.8, zorder=2)
zoom.text(.035, .97,
          r"Fit sui tre punti: $P=0.20,\ 0.22,\ 0.25$" + "\n" +
          r"$Z_\uparrow=2.313\sqrt{P-0.19451}$" + "\n" +
          r"$Z_\downarrow=2.123\sqrt{P-0.19476}$",
          transform=zoom.transAxes, va="top", fontsize=10.5,
          bbox=dict(boxstyle="round,pad=.4", fc="white", ec="#dddddd", alpha=.95))
zoom.legend(handles=[Line2D([], [], color="#555555", ls="--", lw=1.8, label="Fit a radice"),
                     Line2D([], [], color="#555555", ls=":", lw=1.8, label="Prolungamento del fit")],
            loc="lower right", frameon=False, fontsize=10)

fig.text(.075, .125,
         "Punti pieni: verifica su tutta la griglia.  Vuoti: verifica nella finestra attorno a kF.  Con croce: non verificato.",
         fontsize=9.5, color="#555555")
fig.text(.075, .065,
         "I valori 0.19451 e 0.19476 sono zeri estrapolati dai fit, non determinazioni indipendenti di Pc.",
         fontsize=10, color="#555555")
for extension in ("png", "pdf", "svg"):
    fig.savefig(OUT / f"z_vs_p_gm150.{extension}", dpi=180)
plt.close(fig)
print(OUT / "z_vs_p_gm150.png")
