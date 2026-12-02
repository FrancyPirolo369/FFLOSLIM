#!/usr/bin/env python3
"""Plot the low-frequency DOS estimate from the audited g=-1.5 states."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out/integration_audit/audit_gm150_20261127"
rows = json.loads((OUT / "dos_matsubara_results.json").read_text())


def dos_ratio(row, frequency):
    # Input is normalized to the finite-frequency free DOS average.
    # Restore normalization to the zero-frequency free DOS instead.
    mu = 1 + row["P"] if row["spin"] == "up" else 1 - row["P"]
    free_factor = 0.5 + math.atan(mu / frequency) / math.pi
    return row["samples"][format(frequency, "g")] * free_factor


plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 14,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white", "font.family": "DejaVu Sans",
})
fig, ax = plt.subplots(figsize=(7.6, 5.4))
fig.subplots_adjust(left=.14, right=.97, bottom=.20, top=.82)
fig.suptitle(r"$N(0)$ contro $P$ — $g=-1.5$", fontsize=19, y=.96)
fig.text(.5, .875, "Stima dal plateau a bassa frequenza in Matsubara",
         ha="center", color="#555555", fontsize=11)

table = []
for spin, color, marker, label in (
    ("up", "#0072B2", "o", r"$\uparrow$"),
    ("dn", "#D55E00", "s", r"$\downarrow$"),
):
    selected = sorted((r for r in rows if r["spin"] == spin), key=lambda r: r["P"])
    p = [r["P"] for r in selected]
    n0 = [dos_ratio(r, 1e-7) for r in selected]
    ax.plot(p, n0, marker=marker, color=color, lw=1.6, ms=7, label=label)
    drift = max(abs(dos_ratio(r, 1e-6) - n) for r, n in zip(selected, n0))
    increasing = all(b > a for a, b in zip(n0, n0[1:]))
    print(f"{spin}: monotone increasing={increasing}; "
          f"{n0[0]:.6f} -> {n0[-1]:.6f}; low-frequency drift <= {drift:.6g}")
    for row, value in zip(selected, n0):
        table.append((row["P"], spin, value, dos_ratio(row, 1e-6)))

ax.axhline(1, color="#777777", ls="--", lw=1.1)
ax.text(.455, 1.006, "gas libero", ha="right", va="bottom", color="#666666", fontsize=10)
ax.set(xlabel=r"Polarizzazione $P$",
       ylabel=r"$N_\sigma(0)\,/\,N_{\mathrm{libero},\sigma}(0)$",
       xlim=(.19, .46), ylim=(.65, 1.035))
ax.set_xticks([.20, .25, .30, .35, .40, .45])
ax.set_yticks([.7, .8, .9, 1.0])
ax.grid(alpha=.20)
ax.legend(loc="lower right", frameon=False, fontsize=15, ncol=2)
fig.text(.14, .055,
         r"Punti: $\omega/E_F=10^{-7}$. Linee: guida visiva, senza fit.",
         color="#555555", fontsize=10)
for extension in ("png", "pdf"):
    fig.savefig(OUT / f"n0_vs_p_gm150.{extension}", dpi=180)
plt.close(fig)
with (OUT / "n0_vs_p_gm150.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["P", "spin", "N0_over_Nfree_estimate_w1e-7", "comparison_w1e-6"])
    writer.writerows(sorted(table))
print(OUT / "n0_vs_p_gm150.png")
