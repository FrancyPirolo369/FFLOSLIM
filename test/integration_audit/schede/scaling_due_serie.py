#!/usr/bin/env python3
"""Scaling critico sulle due serie Matsubara a coupling fisso (27 nov): G = 0.0952 (radice_P<P>.esito) e g = -1.5 (radice_P<P>_gm150.esito).
Figura 1: d*(P) in scala lineare e log-log contro P - Pc.   Figura 2: Z(1e-6) contro P - Pc e contro d*.
Pc di ciascuna serie = estrapolazione lineare di sqrt(d*) dai due punti piu' vicini al critico (0.20/0.22 e 0.42/0.45).
Uso (da X_FFLO_SLIM):  FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/scaling_due_serie.py"""
import glob
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = "out/report_20261103/mini_sct/"
OUT = "out/integration_audit/"


def serie(sfx):
    righe = []
    for f in glob.glob(R + "radice_P0.*.esito"):
        m = re.match(r".*radice_P([\d.]+?)(_gm150)?\.esito$", f)
        if (m.group(2) or "") != sfx:
            continue
        t = open(f).read()
        cand = re.search(r"candidato (\S+)", t).group(1)
        zu = float(re.search(r"\nup: .*?Z\(1e-6,1e-4,1e-2\) [\d.]+->([\d.]+)", t).group(1))
        zd = float(re.search(r"\ndn: .*?Z\(1e-6,1e-4,1e-2\) [\d.]+->([\d.]+)", t).group(1))
        ver = t.strip().splitlines()[-1].split()[0]
        tab = open(f[:-6] + ".txt").read()
        d = float([x for x in tab.splitlines() if cand + " " in x][0].split()[0])
        righe.append((float(m.group(1)), d, zu, zd, ver))
    righe.sort()
    return np.array([r[:4] for r in righe]), [r[4] for r in righe]


S = {"g = −1.5": serie("_gm150"), "g = 0.0952": serie("")}
COL = {"g = −1.5": "#0072B2", "g = 0.0952": "#D55E00"}          # Okabe-Ito: sicuri per daltonici
PC = {}
for k, (a, _) in S.items():
    P, s = a[:2, 0], np.sqrt(a[:2, 1])
    PC[k] = P[0] - s[0] * (P[1] - P[0]) / (s[1] - s[0])

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6})


def marca(ax, k, x, y, ver, **kw):
    a = np.array([v.startswith("VERIFICATO") for v in ver])
    ax.plot(x, y, "-", color=COL[k], lw=1.0, alpha=0.5)
    ax.plot(x[a], y[a], "o", color=COL[k], ms=6, mec="white", mew=1.2, label=kw.get("label"))
    if (~a).any():
        ax.plot(x[~a], y[~a], "o", mfc="white", mec=COL[k], ms=6, mew=1.4, label=f"{k}: non verificato")


# ---------------- figura 1: d*(P) ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
k = "g = −1.5"
a, ver = S[k]
P, d = a[:, 0], a[:, 1]
marca(a1, k, P, d, ver, label=k)
lin = P >= 0.35
c = np.polyfit(P[lin], d[lin], 1)
pp = np.linspace(0.17, 0.92, 300)
a1.plot(pp, np.polyval(c, pp), "--", color="#555555", lw=1.1, label=f"campo medio: retta su P ≥ 0.35 (pendenza {c[0]:.3f})")
s = np.polyfit(P[:3], np.sqrt(d[:3]), 1)
pq = np.linspace(PC[k], 0.30, 200)
a1.plot(pq, np.polyval(s, pq) ** 2, ":", color="#555555", lw=1.6, label=f"(P − Pc)²: √d* lineare su 0.20–0.25, Pc = {PC[k]:.3f}")
a1.set_ylim(-0.003, 0.088)
a1.set_xlim(0.16, 0.93)
a1.set_xlabel("P")
a1.set_ylabel("d*  (distanza dal critico allo stato a g fisso)")
a1.set_title("(a) serie g = −1.5: d*(P)", loc="left")
a1.legend(frameon=False, fontsize=8.5, loc="upper left")

for k, (a, ver) in S.items():
    x = a[:, 0] - PC[k]
    marca(a2, k, x, a[:, 1], ver, label=f"{k}  (Pc = {PC[k]:.3f})")
def guida(ax, x0, y0, e, x1, x2, lab, fat, dove="destra", dy=4):
    xx = np.array([x1, x2])
    yy = fat * y0 * (xx / x0) ** e
    ax.plot(xx, yy, "-", color="#999999", lw=0.9, zorder=1)
    i = 1 if dove == "destra" else 0
    ax.annotate(lab, (xx[i], yy[i]), fontsize=8, color="#666666", ha="right" if i else "left", va="bottom",
                xytext=(0, dy), textcoords="offset points")


am, ag = S["g = −1.5"][0], S["g = 0.0952"][0]
xm, xg = am[:, 0] - PC["g = −1.5"], ag[:, 0] - PC["g = 0.0952"]
guida(a2, xm[0], am[0, 1], 2, 0.008, 0.12, "pendenza 2", 2.2, "destra")
guida(a2, xm[-1], am[-1, 1], 1, 0.07, 0.75, "pendenza 1 (campo medio)", 1.7)
guida(a2, xg[0], ag[0, 1], 2, 0.022, 0.6, "pendenza 2", 0.35)
a2.axhspan(3e-3, 1e-2, color="#f2f2f2", zorder=0)
a2.text(0.0075, 5.5e-3, "passaggio di regime (serie −1.5)", fontsize=8, color="#666666", va="center")
a2.set_xscale("log")
a2.set_yscale("log")
a2.set_xlabel("P − Pc")
a2.set_ylabel("d*")
a2.set_title("(b) le due serie: d* contro P − Pc", loc="left")
a2.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(OUT + "scaling_due_serie_d.png", dpi=150)
fig.savefig(OUT + "scaling_due_serie_d.pdf")

# ---------------- figura 2: Z ----------------
fig, (b1, b2) = plt.subplots(1, 2, figsize=(11, 4.4))
for k, (a, ver) in S.items():
    x = a[:, 0] - PC[k]
    marca(b1, k, x, a[:, 2], ver, label=f"{k}  Z↑")
    b1.plot(x, a[:, 3], "s", mfc="none", mec=COL[k], ms=4.5, mew=1.0, alpha=0.8, label=f"{k}  Z↓")
    marca(b2, k, a[:, 1], a[:, 2], ver, label=f"{k}  Z↑")
    b2.plot(a[:, 1], a[:, 3], "s", mfc="none", mec=COL[k], ms=4.5, mew=1.0, alpha=0.8, label=f"{k}  Z↓")
guida(b1, xg[0], ag[0, 2], 1, 0.02, 0.6, "pendenza 1", 0.55)
guida(b1, xg[0], ag[0, 2], 0.5, 0.02, 0.6, "pendenza 1/2", 0.55)
b1.set_xscale("log")
b1.set_yscale("log")
b1.set_ylim(4e-3, 4)
b1.set_xlabel("P − Pc")
b1.set_ylabel("Z(iω = 1e-6) a kF")
b1.set_title("(a) Z contro P − Pc", loc="left")
b1.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
guida(b2, ag[0, 1], ag[0, 2], 0.5, 4e-6, 2e-2, "pendenza 1/2 (OZ, z = 2)", 0.3, "destra", -62)
b2.set_xscale("log")
b2.set_yscale("log")
b2.set_ylim(4e-3, 4)
b2.set_xlabel("d*")
b2.set_ylabel("Z(iω = 1e-6) a kF")
b2.set_title("(b) Z contro d*", loc="left")
b2.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.tight_layout()
fig.savefig(OUT + "scaling_due_serie_z.png", dpi=150)
fig.savefig(OUT + "scaling_due_serie_z.pdf")

# ---------------- figura 3: e' una radice?  assi lineari, Z² (radice in P = retta) e d* ----------------
fig, (c1, c2, c3) = plt.subplots(1, 3, figsize=(13.5, 4.2))
k = "g = −1.5"
a, ver = S[k]
P, d, zu = a[:, 0], a[:, 1], a[:, 2]
v = P <= 0.36
fz = np.polyfit(P[:3], zu[:3] ** 2, 1)               # Z² lineare su 0.20-0.25 (fit di Codex)
fd = np.polyfit(P[:2], d[:2], 1)                     # d* lineare su 0.20-0.22 (campo medio)
fs = np.polyfit(P[:3], np.sqrt(d[:3]), 1)            # sqrt(d*) lineare su 0.20-0.25
P0z, P0d, P0s = -fz[1] / fz[0], -fd[1] / fd[0], -fs[1] / fs[0]
marca(c1, k, P[v], zu[v] ** 2, ver[:v.sum()], label="Z↑²  (g = −1.5)")
pp = np.linspace(P0z, 0.36, 50)
c1.plot(pp, np.polyval(fz, pp), "--", color="#555555", lw=1.1, label=f"retta su 0.20–0.25: zero {P0z:.4f}")
c1.axvline(P0s, color="#999999", lw=0.9, ls=":", label=f"zero di √d*: {P0s:.4f}")
c1.set_xlim(0.17, 0.37)
c1.set_ylim(-0.03, 0.6)
c1.set_xlabel("P")
c1.set_ylabel("Z↑²")
c1.set_title("(a) g = −1.5: Z² contro P (radice = retta)", loc="left")
c1.legend(frameon=False, fontsize=8, loc="upper left")

w = P <= 0.31
marca(c2, k, P[w], d[w], ver[:w.sum()], label="d*  (g = −1.5)")
pp = np.linspace(P0d, 0.31, 50)
c2.plot(pp, np.polyval(fd, pp), "--", color="#555555", lw=1.1, label=f"lineare (campo medio) su 0.20–0.22: zero {P0d:.4f}")
pp = np.linspace(P0s, 0.31, 100)
c2.plot(pp, np.polyval(fs, pp) ** 2, ":", color="#555555", lw=1.6, label=f"(P − Pc)²: √d* lineare su 0.20–0.25, zero {P0s:.4f}")
c2.set_xlim(0.17, 0.32)
c2.set_ylim(-0.0005, 0.0135)
c2.set_xlabel("P")
c2.set_ylabel("d*")
c2.set_title("(b) g = −1.5: d* vicino a Pc", loc="left")
c2.legend(frameon=False, fontsize=8, loc="upper left")

k = "g = 0.0952"
a, ver = S[k]
P, zu = a[:, 0], a[:, 2]
w = P <= 0.61
marca(c3, k, P[w], zu[w] ** 2, ver[:w.sum()], label="Z↑²  (G = 0.0952)")
f2 = np.polyfit(P[:2], zu[:2] ** 2, 1)
pp = np.linspace(-f2[1] / f2[0], 0.61, 50)
c3.plot(pp, np.polyval(f2, pp), "--", color="#555555", lw=1.1, label=f"retta sui primi due punti: zero {-f2[1] / f2[0]:.3f}")
sl = np.diff(zu[w] ** 2) / np.diff(P[w])
c3.text(0.425, 0.016, f"pendenza di Z² fra punti vicini:\n{sl[0]:.3f} → {sl[-1]:.3f}  (×{sl[-1] / sl[0]:.0f})", fontsize=8, color="#444444")
c3.set_xlim(0.40, 0.62)
c3.set_xlabel("P")
c3.set_ylabel("Z↑²")
c3.set_title("(c) G = 0.0952: Z² contro P", loc="left")
c3.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(OUT + "scaling_due_serie_radice.png", dpi=150)
fig.savefig(OUT + "scaling_due_serie_radice.pdf")
print(f"g = -1.5: zero di Z² {P0z:.4f}, di d* lineare {P0d:.4f}, di sqrt(d*) {P0s:.4f}")

for k, (a, ver) in S.items():
    print(f"{k}: Pc {PC[k]:.4f}")
    for (P, d, zu, zd), v in zip(a, ver):
        print(f"  {P:.3f}  d* {d:.3e}  Zup {zu:.4f}  Zdn {zd:.4f}  {v}")
