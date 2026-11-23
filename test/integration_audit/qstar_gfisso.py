#!/usr/bin/env python3
"""Q* (posizione del massimo di Pi(Q,0) = minimo di -Re Gamma^-1(Q,0)) contro P, 19 nov 2026.
 - famiglia a coupling fisso (radice, ricetta poliD_nw1120_v1): gli stati FATTO dei registri radice_P<P>.log + il critico M0.40poliKLn1120;
 - per confronto la linea critica Matsubara M<P>poliKL (pin sul massimo, delta 1e-6; ricetta vecchia, NW 280).
Q* dalla Pi(Q,0) salvata nello stato (xs = Q/Q_FF, p0), massimo nella finestra 0 < Q < 2 Q_FF come nel ciclo (WIN_MIN = 0); si
riporta anche quanto il massimo supera Pi(Q_FF,0) (p0 e' gia' Pi - Pi(Q_FF), in unita' 1e-5).
Uso (radice di SLIM): python3 test/integration_audit/qstar_gfisso.py OUTDIR"""
import glob
import math
import os
import re
import sys

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10.5, "axes.labelsize": 11, "legend.fontsize": 9, "legend.frameon": False, "lines.linewidth": 1.6,
    "axes.spines.top": False, "axes.spines.right": False,
})
OUT = sys.argv[1]
R = "out/report_20261103/mini_sct"
INK, MUTED, ACC = "#1f1f1f", "#9a9a9a", "#6741d9"


def qstar(f):
    z = np.load(f)
    x, p = z["xs"], z["p0"]
    win = (x > 0) & (x < 2)
    i = np.flatnonzero(win)[np.argmax(p[win])]
    return float(x[i]), float(p[i])                     # Q*/Q_FF, (Pi(Q*) - Pi(Q_FF)) * 1e5


fam = []
for f in sorted(glob.glob(f"{R}/radice_P*.log")):
    P = float(re.search(r"radice_P([\d.]+)\.log", f).group(1))
    t = open(f).read()
    fatti = re.findall(r" FATTO [\d.]+ ([\d.e+-]+) ([-+][\d.]+) (\S+)", t)
    if fatti:
        storia = fatti[-1][2]
        ver = re.findall(r" (VERIFICATO_FS|VERIFICATO|NON_VERIFICATO) [\d.]+ " + re.escape(storia) + ":", t)
        fam.append((P, *qstar(f"{R}/{storia}.npz"), bool(ver) and ver[-1].startswith("VERIFICATO")))
fam.insert(0, (0.40, *qstar(f"{R}/M0.40poliKLn1120.npz"), True))
fam.sort()
lin = []
for f in sorted(glob.glob(f"{R}/M0.*poliKL.npz")):
    P = float(re.search(r"M([\d.]+)poliKL\.npz", f).group(1))
    lin.append((P, *qstar(f)))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
Pf = np.array([r[0] for r in fam]); xf = np.array([r[1] for r in fam]); ok = np.array([r[3] for r in fam])
qff = lambda P: math.sqrt(1 + P) - math.sqrt(1 - P)
crit = Pf < 0.405                                        # M0.40poliKLn1120: il critico di riferimento (rombo)
nor = ~crit
for j, (y, yl, tit) in enumerate(((xf, r"$Q^*/Q_{FF}$", "posizione del massimo di Pi(Q,0) rispetto a Q_FF"),
                                  (xf * np.array([qff(p) for p in Pf]), r"$Q^*$  (unita' di $k_F$ medio)", "Q* assoluto"))):
    a = ax[j]
    if j == 0:
        a.axhline(1.0, color=INK, lw=0.8, ls=":")
        a.text(0.86, 1.0012, r"$Q_{FF}$", fontsize=9.5, color=INK)
    else:
        PP = np.linspace(0.38, 0.92, 200)
        a.plot(PP, np.sqrt(1 + PP) - np.sqrt(1 - PP), color=INK, lw=0.8, ls=":", label=r"$Q_{FF}(P) = k_{F\uparrow}-k_{F\downarrow}$")
    a.plot(Pf[nor], y[nor], color=ACC, lw=1.5)
    a.plot(Pf[nor & ok], y[nor & ok], "o", color=ACC, ms=7, label="stati normali, g fisso = 0.0953 (verificati)")
    if (nor & ~ok).any():
        a.plot(Pf[nor & ~ok], y[nor & ~ok], "o", mfc="white", mec=ACC, ms=7, label="non verificato (0.80)")
    a.plot(Pf[crit], y[crit], "D", color=INK, ms=7, mfc="white", label="critico a P 0.40 (stesso g)")
    a.set_xlabel("P")
    a.set_ylabel(yl)
    a.set_title(tit, loc="left", fontsize=10.5)
    a.legend(loc="upper right" if j == 0 else "upper left")
fig.suptitle("Sweep in P a coupling fisso (Matsubara, NW 1120): run del 18-19 nov, punti 0.475-0.525 e 0.85-0.90 del 19 pomeriggio", x=0.01, ha="left", fontsize=11.5)
os.makedirs(OUT, exist_ok=True)
fig.savefig(f"{OUT}/qstar_gfisso.png", dpi=150)
fig.savefig(f"{OUT}/qstar_gfisso.pdf")
print("famiglia a g fisso:")
for r in fam:
    print(f"  P {r[0]:<5g}  Q*/Q_FF {r[1]:.4f}  Q* {r[1] * qff(r[0]):.4f}  (Pi(Q*)-Pi(Q_FF)) {r[2]:.2f}e-5  {'' if r[3] else 'NON verificato'}")
print(f"scritto {OUT}/qstar_gfisso.png")
