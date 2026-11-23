#!/usr/bin/env python3
"""3D, ciclo SCT con Sigma(iw) locale: Q*/(k_up - k_dn) contro p, confrontato con la bolla libera agli stessi mu.
La bolla libera e' anche la bolla di MSCT/NSCT, che non ha W.  Legge out/report_20261103/ciclo3d/scan.txt."""
import os, re, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mini_3d import picco

D = "out/report_20261103/ciclo3d/"
os.environ.setdefault("SCAN", "scan3.txt")
righe = []
for l in open(D + os.environ.get("SCAN", "scan2.txt")):
    m = re.search(r"x ([\d.]+) p ([\d.]+): Q\*/dk ([\d.]+) Q\*/kF ([\d.]+) cupola ([-\d.]+)e-5 Pi\(Q\*\)-Pi\(.05dk\) ([-+\d.]+)e-5 1/\(kF a\) ([-+\d.]+)", l)
    if m:
        righe.append([float(v) for v in m.groups()])
a = np.array(righe)
x, p, qs, qkf, cup, dq0, g = a.T
libera = np.array([picco(1 + v, 1 - v)[0] for v in x])
# Curva di Pini (Fig. 4) letta dalla figura; sotto p ~ .25 e' coperta dalla retta 1.2 dk, quindi non la uso
pf, qf = np.loadtxt(D + "pini_fig4.txt").T
dk_kf = lambda p: (1 + p) ** (1 / 3) - (1 - p) ** (1 / 3)
rp = np.convolve(qf / dk_kf(pf), np.ones(5) / 5, mode="same")
buona = (pf >= 0.25) & (pf <= 0.645)
pp, rpp = np.append(pf[buona], 0.658), np.append(rp[buona], 1.076)
xs = np.array([((1 + p) ** (2 / 3) - (1 - p) ** (2 / 3)) / ((1 + p) ** (2 / 3) + (1 - p) ** (2 / 3)) for p in pp])
libera_pini = np.array([picco(1 + v, 1 - v)[0] for v in xs])
vince = dq0 > 0

print("   x      p    1/(kFa)   Q*/dk SCT  libera  SCT/libera-1  Pi(Q*)-Pi(0)[1e-5]")
for i in range(x.size):
    print(f"{x[i]:6.3f} {p[i]:6.4f} {g[i]:+8.4f}  {qs[i]:8.4f} {libera[i]:8.4f}   {100 * (qs[i] / libera[i] - 1):+7.2f}%   {dq0[i]:+8.1f}")

INK, MUTED, BLU, ARANCIO, GRIGIA = "#1f2430", "#6b7280", "#2563a8", "#c8551b", "#e5e7eb"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, (A, B, C) = plt.subplots(1, 3, figsize=(15, 4.6))

A.axhline(1, color=MUTED, lw=1, ls=":")
A.plot(p, libera, "-", color=ARANCIO, lw=2, label="bolla libera (anche MSCT/NSCT)")
A.plot(p, qs, "-o", color=BLU, lw=2, ms=6, label="SCT, $\\Sigma$ locale")
A.plot(pp, rpp, "-", color=INK, lw=2, label="Pini et al., Fig. 4")
A.plot([.658], [1.076], "D", color=INK, ms=7)
A.set_xlabel("polarizzazione p"); A.set_ylabel("$Q^*/(k_\\uparrow-k_\\downarrow)$")
A.set_title("Il massimo in 3D", color=INK); A.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, .07))

B.axhline(0, color=MUTED, lw=1)
B.plot(p, 100 * (qs / libera - 1), "-o", color=BLU, lw=2, ms=6, label="SCT, $\\Sigma$ locale")
B.plot(pp, 100 * (rpp / libera_pini - 1), "-", color=INK, lw=2, label="Pini et al., Fig. 4")
B.plot([.658], [100 * (1.076 / libera_pini[-1] - 1)], "D", color=INK, ms=7)
B.legend(frameon=False, loc="lower left")
B.set_xlabel("polarizzazione p"); B.set_ylabel("$Q^*_{SCT}/Q^*_{libera}-1$ [%]")
B.set_title("Quanto la self-consistenza sposta il massimo", color=INK)

C.axhline(0, color=MUTED, lw=1, ls=":")
C.plot(p, g, "-o", color=BLU, lw=2, ms=6, label="SCT, $\\Sigma$ locale")
C.plot([.434, .658], [0, .643], "D", color=INK, ms=7, label="Pini et al.")
C.set_xlabel("polarizzazione p"); C.set_ylabel("$1/(k_F a)$")
C.set_title("Linea critica", color=INK); C.legend(frameon=False, loc="upper left")

for ax in (A, B, C):
    ax.spines[["top", "right"]].set_visible(False); ax.grid(color=GRIGIA, lw=.6)
fig.tight_layout()
for e in ("png", "pdf"):
    fig.savefig(D + "scan_3d." + e, dpi=160)
print("scritto", D + "scan_3d.png")
