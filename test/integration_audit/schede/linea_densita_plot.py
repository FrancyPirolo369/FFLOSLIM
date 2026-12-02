#!/usr/bin/env python3
"""Linea critica e densita' delle due pipeline, una riga per P (asse y comune):
  (a) g_c(P)   (b) n_up / n_up^libera   (c) n_dn / n_dn^libera     (libera = mu_s / 4 pi; Luttinger = 1)
Valori: out/report_20261103/mini_sct/densita_linea.txt (10 nov) e quadro del 10 nov.  Matsubara: media dei tagli K1 = 4 e 8 dello stimatore
corretto sui cubi della pipeline, barra = meta' della differenza; a .90 e .95 n_dn non misurabile (i due tagli non concordano).
Uso (radice di SLIM): python3 test/integration_audit/schede/linea_densita_plot.py"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/report_20261103/mini_sct/confronto/14_linea_densita"
BLU, ARA = "#2a78d6", "#eb6834"          # frequenze reali, Matsubara (palette validata)
INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"

# P, g_c, n_up/lib, n_dn/lib (None = non disponibile)
REALI = [(0.10, -2.448, 1.0001, 1.0001), (0.20, -1.412, 1.0001, 0.9996), (0.30, -0.5851, 1.0075, 1.0095), (0.40, 0.113, 1.0026, 0.9943),
         (0.50, 0.442, 1.0102, 1.0049), (0.60, 0.6854, None, None), (0.65, 0.840, 0.9953, 0.9884), (0.70, 1.002, 0.9987, 0.9881),
         (0.75, 1.148, 0.9987, 1.0039), (0.80, 1.370, 0.9974, 0.9758), (0.85, 1.528, 0.9969, 0.9689), (0.90, 1.694, 0.9994, 0.9717),
         (0.95, 1.936, 0.9984, 0.9826)]
# P, g_c, fermo, n_up, barra, n_dn, barra (np.nan = non misurabile, None = stato non in locale)
MATS = [(0.10, -2.4186, True, None, 0, None, 0), (0.20, -1.3609, True, 0.993, 0.001, 0.990, 0.0015), (0.30, -0.4778, True, None, 0, None, 0),
        (0.40, 0.2117, True, None, 0, None, 0), (0.50, 0.4994, True, None, 0, None, 0), (0.55, 0.6188, False, None, 0, None, 0),
        (0.60, 0.7493, True, None, 0, None, 0), (0.65, 0.8740, False, 0.9675, 0.0025, 0.886, 0.003), (0.70, 1.0248, True, 0.965, 0.004, 0.862, 0.006),
        (0.75, 1.1918, False, 0.960, 0.005, 0.8265, 0.0045), (0.80, 1.3625, False, 0.9595, 0.0065, 0.7875, 0.0165),
        (0.85, 1.5620, False, 0.954, 0.008, 0.6835, 0.0005), (0.90, 1.8026, True, 0.955, 0.012, np.nan, 0), (0.95, 2.0952, False, 0.957, 0.019, np.nan, 0)]
MANCANO = [0.05, 0.15, 0.25, 0.35, 0.45]

plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 12.5, "axes.titlecolor": INK, "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 3, figsize=(16, 7.2), sharey=True, layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
for a in ax:
    a.grid(color=GRID, lw=0.7)
    a.spines[["top", "right"]].set_visible(False)
    for p in MANCANO:
        a.axhline(p, color=GRID, lw=6, zorder=0, solid_capstyle="butt")
ax[0].text(2.35, 0.10, "bande grigie: nessun punto\na .05 .15 .25 .35 .45\nin nessuna delle due", color=MUTED, fontsize=10, va="center", ha="right")

# (a) g_c
pr = np.array([(p, g) for p, g, *_ in REALI])
ax[0].plot(pr[:, 1], pr[:, 0], "-", color=BLU, lw=2, zorder=2)
ax[0].plot(pr[:, 1], pr[:, 0], "s", color=BLU, ms=8, mec="white", mew=1.5, zorder=3, label="frequenze reali")
pm = np.array([(p, g) for p, g, *_ in MATS])
ax[0].plot(pm[:, 1], pm[:, 0], "-", color=ARA, lw=2, zorder=2)
fe = np.array([(p, g) for p, g, f, *_ in MATS if f])
no = np.array([(p, g) for p, g, f, *_ in MATS if not f])
ax[0].plot(fe[:, 1], fe[:, 0], "o", color=ARA, ms=8.5, mec="white", mew=1.5, zorder=4, label="Matsubara, fermo")
ax[0].plot(no[:, 1], no[:, 0], "o", mfc="white", mec=ARA, mew=2, ms=8.5, zorder=4, label="Matsubara, gira / non conv.")
ax[0].annotate("pin a $Q_{FF}$", (-0.5851, 0.30), xytext=(-78, 4), textcoords="offset points", color=MUTED, fontsize=9.5)
ax[0].annotate("w3", (0.874, 0.65), xytext=(-30, 6), textcoords="offset points", color=MUTED, fontsize=9.5)
ax[0].annotate("w", (0.7493, 0.60), xytext=(-24, 6), textcoords="offset points", color=MUTED, fontsize=9.5)
ax[0].set(title="(a) linea critica $g_c(P)$", xlabel="$g_c$", ylabel="$P$", xlim=(-3.1, 2.4), ylim=(0.0, 1.0))
ax[0].legend(frameon=False, loc="upper left", fontsize=10.5)


def linea(a, xy, c):
    """xy = (P, x) ordinati in P: spezza dove manca un P intermedio (salto > .11), per non disegnare dati che non ci sono"""
    for seg in np.split(xy, np.flatnonzero(np.diff(xy[:, 0]) > 0.11) + 1):
        a.plot(seg[:, 1], seg[:, 0], "-", color=c, lw=2, zorder=2)


def densita(a, i_r, i_m, j_e, titolo, xlim):
    a.axvspan(0.98, 1.02, color="#f1f5f9", zorder=0)
    a.axvline(1.0, color=INK, lw=1, ls="--", zorder=1)
    r = np.array([(p, v[i_r - 2]) for p, g, *v in REALI if v[i_r - 2] is not None])
    linea(a, r, BLU)
    a.plot(r[:, 1], r[:, 0], "s", color=BLU, ms=8, mec="white", mew=1.5, zorder=3)
    m = [(p, row[i_m], row[j_e], row[2]) for p, *_x in MATS for row in [(p, *_x)] if row[i_m] is not None]
    ok = [x for x in m if not np.isnan(x[1])]
    mm = np.array([(p, v) for p, v, e, f in ok])
    linea(a, mm, ARA)
    for p, v, e, f in ok:
        a.errorbar(v, p, xerr=e, fmt="o", color=ARA, mfc=ARA if f else "white", mec=ARA if not f else "white", mew=1.5 if f else 2,
                   ms=8.5, capsize=3, zorder=4)
    for p, v, e, f in m:
        if np.isnan(v):
            a.text(xlim[0] + 0.01 * (xlim[1] - xlim[0]), p, "Matsubara: non misurabile", color=ARA, fontsize=9.5, va="center", ha="left")
    a.text(1.0, 0.985, " Luttinger", color=INK, fontsize=9.5, ha="left", va="top", transform=a.get_xaxis_transform())
    a.set(title=titolo, xlim=xlim)


densita(ax[1], 2, 3, 4, r"(b) maggioritario $n_\uparrow / n_\uparrow^{lib}$", (0.92, 1.03))
densita(ax[2], 3, 5, 6, r"(c) minoritario $n_\downarrow / n_\downarrow^{lib}$", (0.62, 1.06))
for a in ax[1:]:
    a.text(0.03, 0.45, "Matsubara .10, .30–.60:\nstati w non in locale\n(da scaricare)", color=MUTED, fontsize=9.5, va="center", ha="left",
           transform=a.get_xaxis_transform() if False else a.transAxes)
ax[1].set_xlabel("densità / densità libera   (fascia ±2%)")
ax[2].set_xlabel("densità / densità libera   (fascia ±2%)")
fig.suptitle("Linea critica e densità: frequenze reali contro Matsubara (10 nov; Matsubara .65–.95 = stati w3 delle 14:20, .10–.60 = linea w)",
             color=INK, fontsize=13.5, fontweight="bold", x=0.01, ha="left")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
for e in ("png", "pdf"):
    fig.savefig(f"{OUT}.{e}", dpi=140)
print(OUT + ".png")
