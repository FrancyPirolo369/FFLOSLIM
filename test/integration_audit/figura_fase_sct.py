#!/usr/bin/env python3
"""Diagramma di fase 2D nello stile della Fig. 2 dell'articolo (MSCT, NSCT, mean-field, weak-coupling) con in piu' la linea SCT
del ciclo Matsubara sct_poli (storie poliKL, delta 1e-6), 13 nov 2026.
Dati dell'articolo: ~/Desktop/self-c/FIGUREFIRSTPAPER/data (FIG_DATI per cambiarla).  Stessa convenzione per l'asse:
ln(1/k0_F a_2D) = g del ciclo (controllo: NSCT del ciclo 2.336 / 2.727 a P .90 / .95, articolo ~2.4 / ~2.8 per interpolazione).
Uscita: out/matsubara_buono/linea_critica_20261113/phase_diagram_2d_sct.{png,pdf}  (da X_FFLO_SLIM)."""
import os
from pathlib import Path

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans", "font.size": 11.5, "axes.labelsize": 13.0, "xtick.labelsize": 11.0, "ytick.labelsize": 11.0,
    "legend.fontsize": 10.5, "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": 1.1,
    "axes.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
    "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.dash_capstyle": "round", "lines.dotted_pattern": [0.5, 2.5],
    "legend.frameon": False, "legend.borderaxespad": 0.3,
})
COLOR_SCT = "#E4572E"
COLOR_PSCT = "#18B75F"
COLOR_NSCT = "#B03BE6"
COLOR_THEORY = "#111111"
FIGSIZE = (3.95, 3.20)

DATA = Path(os.environ.get("FIG_DATI", Path.home() / "Desktop/self-c/FIGUREFIRSTPAPER/data"))
OUT = Path(os.environ.get("FIG_OUT", "out/matsubara_buono/linea_critica_20261113"))
OUT.mkdir(parents=True, exist_ok=True)

# linea SCT (Matsubara sct_poli, poliKL): P -> (g, Q*/Q_FF); quadro del cluster del 13 nov (0.15 0.45 0.55 0.60 0.80 ancora in convergenza)
SCT = {0.10: (-2.42593, 1.0195), 0.15: (-1.89355, 1.0143), 0.20: (-1.37265, 1.0453), 0.25: (-0.93535, 1.0541),
       0.30: (-0.55562, 1.0555), 0.35: (-0.19683, 1.0458), 0.40: (0.08772, 1.0358), 0.45: (0.30180, 1.0249),
       0.50: (0.47304, 1.0146), 0.55: (0.60152, 1.0151), 0.60: (0.72420, 0.0016), 0.65: (0.85747, 0.0014),
       0.70: (0.99817, 0.0013), 0.75: (1.15573, 0.0012), 0.80: (1.31276, 0.0011), 0.85: (1.48929, 0.0010),
       0.90: (1.70291, 0.0009), 0.95: (1.94821, 0.0009), 0.97: (2.09763, 0.0008)}


def _load_2col(path):
    arr = np.atleast_2d(np.loadtxt(path, comments="#"))
    o = np.argsort(arr[:, 0])
    return arr[o, 0], arr[o, 1]


def _load_multi(path, xcol, ycol):
    arr = np.atleast_2d(np.genfromtxt(path, comments="#", invalid_raise=False))
    x, y = arr[:, xcol], arr[:, ycol]
    m = np.isfinite(x) & np.isfinite(y)
    o = np.argsort(x[m])
    return x[m][o], y[m][o]


def _axes_style(ax):
    ax.set_facecolor("white")
    ax.minorticks_on()
    ax.grid(False)
    ax.tick_params(direction="in", top=True, right=True, which="major", length=6, width=1.1)
    ax.tick_params(direction="in", top=True, right=True, which="minor", length=3, width=0.9)
    for s in ax.spines.values():
        s.set_linewidth(1.1)
        s.set_color("black")


def _label_along(ax, x, y, x0, text, color, offset=7.0, along=0.0, half_width=0.15, fontsize=8.5):
    """testo parallelo alla curva (x, y) all'ascissa x0, spostato di offset punti in perpendicolare (positivo: sopra una curva che sale)"""
    xs = np.array([x0 - half_width, x0, x0 + half_width])
    pts = ax.transData.transform(np.column_stack([xs, np.interp(xs, x, y)]))
    dx, dy = pts[2] - pts[0]
    n = np.hypot(dx, dy)
    ax.annotate(text, xy=(x0, np.interp(x0, x, y)), xytext=((along * dx - offset * dy) / n, (along * dy + offset * dx) / n),
                textcoords="offset points", rotation=np.degrees(np.arctan2(dy, dx)), rotation_mode="anchor",
                ha="center", va="center", color=color, fontsize=fontsize, fontweight="bold")


psc_x, psc_y = _load_multi(DATA / "phase_diagram_NSCTMFS.txt", 2, 3)
nsc1_x, nsc1_y = _load_multi(DATA / "phase_diagram_nsc_new_run.txt", 2, 3)
nsc2_x, nsc2_y = _load_multi(DATA / "phase_diag_nsc_branch2.txt", 2, 3)
wc_x, wc_y = _load_2col(DATA / "phase_diagram_2d_weak_coupling.txt")
_eps0 = np.linspace(1e-5, 1, 8000)                     # mean-field analitico: p_c = eps0 sqrt(2/eps0 - 1), g = ln(eps0/2)/2
mf_x, mf_y = 0.5 * np.log(_eps0 / 2.0), _eps0 * np.sqrt(2.0 / _eps0 - 1.0)

P = np.array(sorted(SCT))
g = np.array([SCT[p][0] for p in P])
ffl = np.array([SCT[p][1] for p in P]) > 0.5
spl = PchipInterpolator(P, g)                          # g(P) monotona: niente oscillazioni fra i punti
pp = np.linspace(P[0], P[-1], 600)
sct_x, sct_y = spl(pp), pp


VARIANTI = {
    # nome: (colore SCT, spessore SCT, punti, spessore delle altre, trasparenza delle altre)
    "A": ("#1F4FBF", 3.0, False, 1.00, 1.00),
    "B": ("#E4572E", 3.2, False, 0.75, 0.55),
    "C": ("#1F4FBF", 2.6, True, 1.00, 1.00),
}


def disegna(nome, ax):
    col, lw, punti, sc, al = VARIANTI[nome]
    ax.plot(psc_x, psc_y, "-", lw=3.2 * sc, color=COLOR_PSCT, alpha=al, zorder=4, label="MSCT")
    ax.plot(nsc1_x, nsc1_y, "--", lw=2.6 * sc, color=COLOR_NSCT, alpha=al, label="NSCT")
    ax.plot(nsc2_x, nsc2_y, "--", lw=2.6 * sc, color=COLOR_NSCT, alpha=al)
    ax.plot(mf_x, mf_y, ":", lw=2.2 * sc, color=COLOR_THEORY, alpha=0.95 * al, zorder=5, label="mean-field")
    ax.plot(wc_x, wc_y, "-.", lw=2.4 * sc, color=COLOR_THEORY, alpha=al, label="weak-coupling")
    ax.plot(sct_x, sct_y, "-", lw=lw, color=col, zorder=6, label="SCT")
    if punti:
        ax.plot(g, P, "o", ms=3.2, mfc=col, mec="white", mew=0.7, zorder=7)
    gc = float(spl(0.575))                              # cambio di instabilita' FFLO -> pBCS fra 0.55 e 0.60
    ax.plot([gc], [0.575], "o", ms=5.5, mfc="white", mec=col, mew=1.6, zorder=8)
    ax.set_xlim(-5.0, 4.0)
    ax.set_ylim(0.0, 1.03)
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel(r"$\ln\!\left(1/k^0_{\mathrm{F}} a_{\mathrm{2D}}\right)$")
    ax.set_ylabel(r"$p$")
    _axes_style(ax)
    leg = ax.legend(frameon=True, fancybox=False, facecolor="white", edgecolor="black", loc="upper left", fontsize=8.4,
                    handlelength=3.0, borderpad=0.3, labelspacing=0.3)
    leg.get_frame().set_linewidth(1.0)
    ax.set_position([0.18, 0.14, 0.79, 0.81])
    _label_along(ax, psc_x, psc_y, -1.60, "N-FFLO", COLOR_PSCT, offset=9)
    _label_along(ax, nsc2_x, nsc2_y, 1.00, "N-pBCS", COLOR_NSCT)
    ax.text(-1.72, 0.035, "N-FFLO", color=COLOR_NSCT, fontsize=8.0, fontweight="bold", ha="center", va="center", alpha=al)
    _label_along(ax, sct_x, sct_y, -0.75, "N-FFLO", col, offset=-8)
    _label_along(ax, sct_x, sct_y, 1.55, "N-pBCS", col, offset=-8)


# scelta (13 nov): B, la SCT in primo piano e le curve dell'articolo sbiadite.  FIG_VARIANTE=A|C per le altre.
nome = os.environ.get("FIG_VARIANTE", "B")
fig, ax = plt.subplots(figsize=FIGSIZE)
disegna(nome, ax)
for ext in (".png", ".pdf"):
    fig.savefig(OUT / f"phase_diagram_2d_sct{ext}", dpi=300, facecolor="white")
plt.close(fig)
print(f"{OUT}/phase_diagram_2d_sct.png (.pdf), variante {nome}")
