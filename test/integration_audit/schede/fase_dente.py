"""Dove stanno le run D (dente 0.75-0.80) sul diagramma di fase: a sinistra il diagramma delle note, a destra lo zoom
col percorso di ogni run, da it1 all'ultima iterazione.  g = tabella dal loop.log (circa 0.004 sotto l'esatto).
P nello zoom = P della pipeline (density_summary), per tutti i punti; a sinistra P_eff come nelle note.
Lanciare con: python3 test/integration_audit/schede/fase_dente.py"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.interpolate import Akima1DInterpolator

import comune  # noqa: F401  (porta nella radice di SLIM)

OUT = "out/report_20261103/fase_dente"
# ===== SCEGLI QUI =====  (nome, P nominale, g per it, gap_up %, gap_down %, posizione etichetta)
RUN = [("0.75", 0.75, [1.1444, 1.1495, 1.1518, 1.1536, 1.1550, 1.1572, 1.1594],
        [.222519, .111699, -.013546, -.128167, -.076972, .051653, .012755],
        [1.915445, 1.606746, 1.349151, 1.051084, .867407, .704533, .610565], (1.175, 0.745, "left")),
       ("0.775 da 0.75", 0.775, [1.1828, 1.1885, 1.1944, 1.2009, 1.2061, 1.2106, 1.2149, 1.2189],
        [.029454, .029039, .151420, .047541, -.009612, -.014760, -.019837, -.039484],
        [5.095402, 4.197903, 3.375871, 2.824916, 2.394637, 2.089875, 1.652231, 1.306561], (1.176, 0.7635, "right")),
       ("0.775 da 0.80", 0.775, [1.3312, 1.3245, 1.3195, 1.3167, 1.3132, 1.3109, 1.3087, 1.3069],
        [.095641, .088199, .124152, .099323, .093734, .046604, .051380, .099514],
        [-2.274066, -1.861719, -1.329246, -.886896, -.397467, -.116799, -.021899, .112345], (1.34, 0.7785, "left")),
       ("0.80 da 0.75", 0.80, [1.2169, 1.2266, 1.2323, 1.2395, 1.2472, 1.2551, 1.2634, 1.2717],
        [-.120886, -.192419, -.064226, .007200, .055885, .091567, .107453, .113534],
        [7.081581, 5.592479, 4.462004, 3.592094, 2.945657, 2.400130, 2.018015, 1.779227], (1.21, 0.7858, "right")),
       ("0.80 da v30L", 0.80, [1.3671, 1.3684, 1.3685, 1.3684, 1.3693, 1.3719, 1.3741, 1.3731],
        [.047892, .063827, .060572, .094763, .108244, .083212, .050692, .082967],
        [.081281, .234425, .255888, .374936, .562452, .554473, .504621, .355904], (1.387, 0.7975, "left"))]
# P_eff, g_c delle note (fase_semplice.py)
NOTE = [(0.1000, -2.4385), (0.2005, -1.3629), (0.2998, -0.5815), (0.3974, -0.0201), (0.5020, 0.4519), (0.6000, 0.6854),
        (0.6520, 0.8421), (0.7027, 1.0062), (0.7489, 1.1502), (0.8039, 1.3669), (0.8539, 1.5417), (0.9032, 1.7044),
        (0.9500, 1.9362), (0.9693, 1.9899), (0.9778, 2.0483), (0.9883, 2.0259)]
# stessi punti con la P della pipeline (density_summary, alpha_0.4)
PIPE = [(0.6504, 0.8421), (0.7010, 1.0062), (0.7459, 1.1502), (0.8002, 1.3669), (0.8499, 1.5417)]
ZOOM = (0.97, 1.60, 0.685, 0.865)
# ======================

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 11,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.linewidth": 0.8})
BLU, BLU_B, VERDE = "#0072B2", "#004A75", "#00785A"


def percorso(p0, up, dn):
    nu, nd = (1 + p0) / 2 * (1 + np.array(up) / 100), (1 - p0) / 2 * (1 + np.array(dn) / 100)
    return (nu - nd) / (nu + nd)


fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 4.6), layout="constrained", width_ratios=(1, 1.25))
# sinistra: come nelle note
pp, gg = np.array(NOTE).T
pf = np.linspace(pp[0], pp[-1], 600)
a.plot(Akima1DInterpolator(pp, gg, method="makima")(pf), pf, "-", color="black", lw=1.2, zorder=1, label="SCT, note")
a.plot(gg, pp, "o", mfc=BLU, mec=BLU_B, ms=4.5, mew=0.7, ls="none", zorder=2)
a.plot([r[2][-1] for r in RUN], [percorso(r[1], r[3], r[4])[-1] for r in RUN], "o", mfc="none", mec=VERDE, ms=7, mew=1.3,
       ls="none", zorder=3, label="run D, ultima iterazione")
a.add_patch(Rectangle((ZOOM[0], ZOOM[2]), ZOOM[1] - ZOOM[0], ZOOM[3] - ZOOM[2], fill=False, ec="0.45", lw=0.8))
a.set(xlabel=r"$g_c$", ylabel=r"$P$", xlim=(-2.8, 2.8), ylim=(0.0, 1.0))
a.legend(frameon=False, loc="upper left", fontsize=9.5)
# destra: zoom sull'asse P della pipeline
pp, gg = np.array(PIPE).T
pf = np.linspace(pp[0], pp[-1], 300)
b.plot(Akima1DInterpolator(pp, gg, method="makima")(pf), pf, "-", color="black", lw=1.2, zorder=1, label="SCT, note")
b.plot(gg, pp, "o", mfc=BLU, mec=BLU_B, ms=6.5, mew=0.9, ls="none", zorder=2)
pc = np.array([pp[1], pp[-1]])
b.plot(gg[[1, -1]], pc, ":", color="0.45", lw=1.0, zorder=1, label="retta fra 0.70 e 0.85")
for i, (nome, p0, g, up, dn, off) in enumerate(RUN):
    pr = percorso(p0, up, dn)
    b.plot(g[:-1], pr[:-1], "-", color=VERDE, lw=1.3, zorder=3, label="run D, da it1 all'ultima" if i == 0 else None)
    b.plot(g[0], pr[0], "o", color=VERDE, ms=3.5, zorder=3)
    b.annotate("", xy=(g[-1], pr[-1]), xytext=(g[-2], pr[-2]), zorder=4,
               arrowprops=dict(arrowstyle="-|>", color=VERDE, lw=1.3, mutation_scale=11, shrinkA=0, shrinkB=0))
    b.text(off[0], off[1], nome, fontsize=9, ha=off[2], color="0.15")
b.set(xlabel=r"$g_c$", ylabel=r"$P$", xlim=ZOOM[:2], ylim=ZOOM[2:])
b.legend(frameon=False, loc="upper left", fontsize=9.5)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=170)
print(f"{OUT}.png")
for r in RUN:
    pr = percorso(r[1], r[3], r[4])
    print(f"{r[0]:14s} P {pr[0]:.4f} -> {pr[-1]:.4f}   g {r[2][0]:.4f} -> {r[2][-1]:.4f}   "
          f"dalla retta {r[2][-1] - np.interp(pr[-1], pc, gg[[1, -1]]):+.3f}   dalla linea delle note "
          f"{r[2][-1] - float(Akima1DInterpolator(pp, gg, method='makima')(pr[-1])):+.3f}")
