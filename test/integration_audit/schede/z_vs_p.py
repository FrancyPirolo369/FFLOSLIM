#!/usr/bin/env python3
"""Z_sigma lungo la serie a coupling fisso G = 0.0952 (Matsubara, radice v3): Z(w=1e-6) dalle verifiche radice_P*.esito, d* = distanza.
(a) Z contro d*  (b) Z contro P - P_c (P_c = 0.40, critico a delta 1e-6)  (c) d* contro P - P_c  (d) d ln d*/dP: dati contro
(dg/dP)_d / |dg/d ln d|_P (valori delle note 20-25 nov) e contro il campo medio |dg/d ln d| = 4 pi d.
Uso (da X_FFLO_SLIM): FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/z_vs_p.py"""
import glob, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct/"
OUT = "out/integration_audit/z_vs_p"
rows = []
for f in sorted(glob.glob(R + "radice_P*.esito")):
    P = float(re.search(r"radice_P([\d.]+)\.esito", f).group(1))
    t = open(f).read()
    ver = re.search(r"verifica (M\S+)", t).group(1)
    l = [x for x in open(R + ver + ".log") if "distanza" in x][-1]
    zu, zu4 = (float(v) for v in re.search(r"up ([\d.e-]+)/([\d.e-]+)/[\d.e-]+ m\*", l).groups())
    zd, zd4 = (float(v) for v in re.search(r"dn ([\d.e-]+)/([\d.e-]+)/[\d.e-]+ m\*", l).groups())
    d = float(re.search(r"distanza ([\d.e+-]+)", l).group(1))
    rows.append((P, d, zu, zd, zu4, zd4))
P, d, zu, zd, zu4, zd4 = np.array(sorted(rows)).T
PC = 0.40
x = P - PC
BLU, ARA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f2430", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 11.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 12, "axes.titlecolor": INK, "axes.titlelocation": "left"})
fig, ax = plt.subplots(1, 4, figsize=(21, 5.6), layout="constrained")
for a in ax:
    a.grid(color=GRID, lw=0.7)
    a.spines[["top", "right"]].set_visible(False)
from scipy.optimize import curve_fit
vic = P <= 0.55
pf = np.linspace(PC, 0.92, 300)
# (a) Z contro P, scala lineare: radice da P_c contro i dati
for z, c, lab in ((zu, BLU, "Z↑"), (zd, ARA, "Z↓")):
    ax[0].plot(P, z, "o", color=c, ms=7, mec="white", mew=1.2, label=lab + " (ω = 1e-6)", zorder=3)
    A = np.sum(z[vic] * np.sqrt(x[vic])) / np.sum(x[vic])                      # minimi quadrati di A sqrt(P - P_c), P <= 0.55
    ax[0].plot(pf, A * np.sqrt(pf - PC), color=c, lw=1.2, ls="--", zorder=2)
    p, _ = curve_fit(lambda t, A_, P0, b: A_ * np.clip(t - P0, 0, None) ** b, P[vic], z[vic], p0=(1, 0.37, 1.8),
                     bounds=([0, 0.30, 0.3], [1e3, 0.4199, 4]))
    pp = pf[(pf > p[1]) & (pf <= 0.62)]
    ax[0].plot(pp, p[0] * (pp - p[1]) ** p[2], color=c, lw=2, zorder=2)
    ax[0].text(0.625, p[0] * (0.62 - p[1]) ** p[2], f"(P − {p[1]:.3f})^{p[2]:.2f}", color=c, fontsize=9.5, ha="left", va="center")
for z4, c in ((zu4, BLU), (zd4, ARA)):
    ax[0].plot(P, z4, "o", mfc="none", mec=c, ms=9, mew=1.3, zorder=2)
ax[0].plot([], [], "o", mfc="none", mec=MUTED, ms=9, mew=1.3, label="aperti: ω = 1e-4")
# frequenze reali alla stessa d* (Z(iw = 1e-6) dalle cube, out/integration_audit/z_freq_reali.txt; dfixpk dove c'e', altrimenti dfixg)
RF = [(0.45, 0.0297, 0.0139), (0.50, 0.0675, 0.0292), (0.60, 0.1905, 0.0761), (0.70, 0.3197, 0.1226), (0.75, 0.3917, 0.1452), (0.90, 0.5907, 0.1903)]
rf = np.array(RF)
ax[0].plot(rf[:, 0], rf[:, 1], "s", mfc="none", mec=INK, ms=11, mew=1.4, zorder=4)
ax[0].plot(rf[:, 0], rf[:, 2], "s", mfc="none", mec=INK, ms=11, mew=1.4, zorder=4)
ax[0].plot([], [], "s", mfc="none", mec=INK, ms=11, mew=1.4, label="quadrati: freq. reali (stessa d*)")
ax[0].axvline(PC, color=INK, lw=1, ls=":")
ax[0].text(PC + 0.004, 0.27, "P_c = 0.40\n(δ = 1e-6)", color=INK, fontsize=9.5, va="top")
ax[0].text(0.43, 0.635, "tratteggio: A √(P − P_c)\npieno: A (P − P0)^b\n(fit su P ≤ 0.55)", color=MUTED, fontsize=9.5, va="top")
ax[0].set(xlim=(0.38, 0.92), ylim=(0, 0.65), title="(a) Z contro P", xlabel="P", ylabel="Z(kF) a ω = 1e-6")
ax[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0.06, 0.80), fontsize=10)
# (b) Z contro sqrt(d*): retta per l'origine se Z ~ sqrt(d*)
sq = np.sqrt(d)
for z, c, lab in ((zu, BLU, "Z↑"), (zd, ARA, "Z↓")):
    ax[1].plot(sq, z, "o", color=c, ms=7, mec="white", mew=1.2, label=lab, zorder=3)
    k = np.sum(z[vic] * sq[vic]) / np.sum(sq[vic] ** 2)
    ax[1].plot([0, sq.max()], [0, k * sq.max()], color=c, lw=1.2, ls="--", zorder=2)
for z4, c in ((zu4, BLU), (zd4, ARA)):
    ax[1].plot(sq, z4, "o", mfc="none", mec=c, ms=9, mew=1.3, zorder=2)
ax[1].plot([], [], "o", mfc="none", mec=MUTED, ms=9, mew=1.3, label="aperti: ω = 1e-4")
ax[1].text(0.003, 0.6, "tratteggio: retta per l'origine\n(fit su P ≤ 0.55)", color=MUTED, fontsize=9.5, va="top")
ax[1].set(xlim=(0, None), ylim=(0, 0.65), title="(b) Z contro √d*: retta finché P ≲ 0.6", xlabel="√d*", ylabel="Z(kF) a ω = 1e-6")
ax[1].legend(frameon=False, loc="lower right")
# (c) d* contro P, scala lineare
ax[2].plot(P, 1e3 * d, "o-", color=INK, ms=7, mec="white", mew=1.2, lw=1.5, label="d* (serie a g fisso)", zorder=3)
sl = d[0] / x[0]
ax[2].plot(pf, 1e3 * sl * (pf - PC), color=MUTED, lw=1.2, ls="--", label="campo medio: lineare da P_c\n(pendenza del primo punto)")
ax[2].axvline(PC, color=INK, lw=1, ls=":")
ax[2].set(xlim=(0.38, 0.92), ylim=(0, 8.5), title="(c) d* contro P: non lineare", xlabel="P", ylabel="d*  (×10⁻³)")
ax[2].legend(frameon=False, loc="upper left")
# (d) d ln d*/dP: dati contro formula, scala lineare
Pm = 0.5 * (P[1:] + P[:-1])
dl = np.diff(np.log(d)) / np.diff(P)
ax[3].plot(Pm, dl, "o-", color=INK, ms=6, mec="white", mew=1.2, lw=1.5, label="dati: Δ ln d* / ΔP")
Pn = np.array([0.45, 0.50, 0.60])
dgdP = np.array([4.06, 3.36, 2.92])
dgdl = np.array([0.10, 0.14, 0.21])
ax[3].plot(Pn, dgdP / dgdl, "D", color=BLU, ms=9, mec="white", mew=1.2, label="(∂g/∂P)_d / |∂g/∂ln d|_P  (SCT, note)")
mf = dgdP / (4 * np.pi * np.interp(Pn, P, d))
ax[3].text(0.97, 0.62, "campo medio (|∂g/∂ln d| = 4π d*):\n" + "\n".join(f"P {p_:.2f}: {v:,.0f}" for p_, v in zip(Pn, mf)) + "\n(fuori scala)",
           transform=ax[3].transAxes, color=ARA, fontsize=9.5, ha="right", va="top")
ax[3].set(ylim=(0, 50), title="(d) pendenza di ln d*: retroazione SCT", xlabel="P", ylabel="d ln d* / dP")
ax[3].legend(frameon=False, loc="upper right", fontsize=10)
fig.suptitle("Serie Matsubara a coupling fisso G = 0.0952 (verifiche radice v3, δ del critico 1e-6): Z ∝ √d* regge, ma d* non è lineare in P − P_c",
             color=INK, fontsize=13, x=0.01, ha="left")
fig.savefig(OUT + ".png", dpi=110)
fig.savefig(OUT + ".pdf")
for r in zip(P, d, zu, zd):
    print("P %.3f d* %.3e Zup %.4f Zdn %.4f" % r)
print(OUT + ".png")
