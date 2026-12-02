#!/usr/bin/env python3
"""Quanto il massimo di ReGamma^-1(Q, 0) vicino a Q_FF si discosta da k_up - k_dn, in 2D.
Q* = massimo locale con Q > Q_FF, sulla riga salvata negli stati (Matsubara) o nella tabella (pipeline).  Dove la cupola e' sotto SOGLIA il massimo sta a Q_FF.
La forma del massimo si prende con una parabola attorno al picco, perche' una Pchip ha il massimo sempre su un nodo.
Uso (radice di SLIM): python3 test/integration_audit/schede/qstar.py    Figura: out/report_20261103/mini_sct/confronto/7_qstar.png"""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct/"
SOLO_PIPE = os.environ.get("SOLO_PIPE", "0") == "1"      # solo la pipeline, per le figure da spedire
SOLO_1E6 = os.environ.get("SOLO_1E6", "0") == "1"       # solo pipeline a delta 1e-6, senza i punti in TOGLI
TOGLI = [float(x) for x in os.environ.get("TOGLI", "").split()]
OUT = R + ("confronto/7_qstar_1e6" if SOLO_1E6 else "confronto/7_qstar_pipeline" if SOLO_PIPE else "confronto/7_qstar")
# Pipeline a pin sul massimo: valori del quadro per le run L6tM, che non ho in locale come tabelle
L6TM = {0.10: (1.0205, 104.9), 0.20: (1.0310, 64.1), 0.40: (1.0335, 2.4)}
TABELLE = {0.30: "P0p30_L6tT", 0.50: "P0p50_v30L", 0.60: "P0p60_v30L", 0.65: "P0p65_v30L", 0.70: "P0p70_v30L", 0.75: "P0p75_v30L", 0.80: "P0p80_v30L", 0.85: "P0p85_cvugtO"}
FERME = {"M0.20", "M0.65", "M0.70", "M0.75", "M0.80", "M0.85p"}


def massimo(x, y):
    """Massimo locale per Q > Q_FF, rispetto a Q_FF: (Q*/Q_FF, cupola)."""
    o = np.argsort(x)
    u, i = np.unique(np.asarray(x)[o], return_index=True)
    v = np.asarray(y)[o][i]
    k = np.flatnonzero((u >= 1.0) & (u < 1.3))
    j = k[int(np.argmax(v[k]))]
    if j == k[0] or v[j] - np.interp(1.0, u, v) < 1e-3:
        return 1.0, 0.0
    # parabola sui punti entro il 15% superiore della cupola, se ne bastano
    c = v[j] - np.interp(1.0, u, v)
    s = np.flatnonzero((v > v[j] - 0.15 * c) & (np.abs(u - u[j]) < 0.05))
    if s.size >= 5:
        a = np.polyfit(u[s], v[s], 2)
        if a[0] < 0:
            return float(-a[1] / (2 * a[0])), float(c)
    return float(u[j]), float(c)


def stato(tag):
    f = R + tag + ".npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return massimo(z["xs"], z["p0"])


def tabella(run):
    fs = sorted(glob.glob(f"out/cluster/{run}/iter*/pairbuild/pair/pair_gamma_table.npz"))
    if not fs:
        return None
    z = np.load(fs[-1], allow_pickle=True)
    q, w = np.asarray(z["q"]), np.asarray(z["omega"])
    r = np.asarray(z["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
    P = float(run[3:5]) / 100
    return massimo(q / (np.sqrt(1 + P) - np.sqrt(1 - P)), 1e5 * r)


vecchio = {P: stato(f"SK{P:.2f}_max") for P in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)}
nuovo = {P: (stato(t), t in FERME) for P, t in ((0.10, "M0.10"), (0.20, "M0.20"), (0.30, "M0.30"), (0.40, "M0.40"), (0.50, "M0.50"), (0.65, "M0.65"), (0.70, "M0.70"), (0.75, "M0.75"), (0.80, "M0.80"), (0.85, "M0.85p"))}
fitta = {P: stato(t) for P, t in ((0.20, "M0.20f2"), (0.75, "M0.75f2"), (0.80, "M0.80f2"), (0.85, "M0.85f2"))}
pipe = dict(L6TM)
for P, run in TABELLE.items():
    v = tabella(run)
    if v is not None:
        pipe[P] = v


def righe_esatte(tag):
    """delta 1e-4: integrale statico esatto sugli stati della pipeline (test/static_gamma.py), righe ogni .01 Q_FF a P <= .40, piu' rade sopra."""
    z = np.load(f"out/static_gamma/d1e4/{tag}.npz", allow_pickle=True)
    q = np.asarray(z["q"]) / float(z["qff"])
    o = np.argsort(q)
    x, y = q[o], 1e5 * np.asarray(z["re_inv_exact"])[o]
    k = np.flatnonzero((x >= 1.0) & (x < 1.3))
    j = k[int(np.argmax(y[k]))]
    c = y[j] - np.interp(1.0, x, y)
    if j == k[0]:
        return 1.0, 0.0
    a = np.polyfit(x[j - 1:j + 2], y[j - 1:j + 2], 2)
    return float(-a[1] / (2 * a[0])), float(c)


d1e4 = {P: righe_esatte(t) for P, t in ((0.10, "P0p10_d1e4_it30"), (0.20, "P0p20_d1e4_it30"), (0.30, "P0p30_d1e4_it30"), (0.40, "P0p40_d1e4_it30"), (0.70, "P0p70_d1e4_it35"),
                                        (0.75, "P0p75_d1e4_it35"), (0.80, "P0p80_d1e4m_it25"), (0.85, "P0p85_d1e4m_it40"), (0.90, "P0p90_d1e4m_it40"), (0.95, "P0p95_d1e4m_it40"))}
for P, run in ((0.50, "P0p50_d1e4"), (0.65, "P0p65_d1e4")):     # solo tabella, con il suo rumore
    v = tabella(run)
    if v is not None:
        d1e4[P] = v
print("delta 1e-4, pipeline: P, Q*/Q_FF-1 [%], cupola [1e-5]")
for P in sorted(d1e4):
    print(f"  {P:.2f}  {100 * (d1e4[P][0] - 1):6.2f}  {d1e4[P][1]:7.1f}")
print("   P    nuovo Q*/Q_FF-1 [%], cupola | griglia f2 | vecchio | pipeline")
for P in sorted(set(vecchio) | set(nuovo) | set(pipe)):
    s = f" {P:.2f}  "
    n = nuovo.get(P, (None, False))[0]
    s += f"{100 * (n[0] - 1):6.2f} {n[1]:7.1f} |" if n else "      -       - |"
    f = fitta.get(P)
    s += f" {100 * (f[0] - 1):6.2f} |" if f else "      - |"
    o = vecchio.get(P)
    s += f" {100 * (o[0] - 1):6.2f} {o[1]:7.1f} |" if o else "      -       - |"
    p = pipe.get(P)
    s += f" {100 * (p[0] - 1):6.2f} {p[1]:7.1f}" if p else "      -"
    print(s)

NEW, OLD, PIPE, INK, MUTED, GRID = "#2563a8", "#c8551b", "#6b7280", "#1f2430", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 12.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 13.5, "axes.titlecolor": INK})
fig, ax = plt.subplots(figsize=(9.6, 5.4), layout="constrained")
ax.axhline(0, color=INK, lw=1)
ax.axvspan(0.55, 1.0, color="#f3f4f6", zorder=0)
ax.text(0.775, 4.75 if SOLO_PIPE else 6.55, "global maximum at $Q\\approx0$ for $\\delta=10^{-6}$\n(this is the local one near $Q_{FF}$)", ha="center", va="top", fontsize=11, color=MUTED)
xs = [p for p in sorted(pipe) if p not in TOGLI]
ax.plot(xs, [100 * (pipe[p][0] - 1) for p in xs], "--s", color=PIPE, lw=1.5, ms=6, label="pipeline, $\\delta=10^{-6}$", zorder=2)
if not SOLO_1E6:
    xs = sorted(d1e4)
    ax.plot(xs, [100 * (d1e4[p][0] - 1) for p in xs], "-.D", color="#0f766e", lw=1.6, ms=5.5, label="pipeline, $\\delta=10^{-4}$", zorder=3)
if not SOLO_PIPE:
    xs = sorted(nuovo)
    ax.plot(xs, [100 * (nuovo[p][0][0] - 1) for p in xs], "-", color=NEW, lw=2.2, zorder=4)
    for p in xs:
        v, fer = nuovo[p]
        ax.plot([p], [100 * (v[0] - 1)], "o", ms=8, mfc=NEW if fer else "white", mec=NEW, mew=1.6, zorder=5)
    ax.plot([], [], "-o", color=NEW, lw=2.2, ms=8, label="Matsubara, $\\delta=10^{-6}$ (open: not stopped)")
ax.set(xlim=(0, 1.0), ylim=(-0.3, 5.0) if SOLO_PIPE else (-0.4, 6.8), xlabel="polarization $P$", ylabel="$Q^*/(k_{F\\uparrow}-k_{F\\downarrow})-1$  [%]", title="How far the maximum near $Q_{FF}$ sits from $k_{F\\uparrow}-k_{F\\downarrow}$, 2D")
ax.grid(color=GRID, lw=0.7)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="center right", fontsize=11.5, bbox_to_anchor=(1.0, 0.56))
for e in ("png", "pdf"):
    fig.savefig(f"{OUT}.{e}", dpi=140)
print(OUT + ".png")

if SOLO_1E6:
    # Altezza del massimo vicino a Q_FF: stessi punti del grafico di Q*, ma qui .70 resta, perche' l'altezza si legge anche quando la posizione non si puo'
    xs = sorted(pipe)
    ys = [pipe[p][1] for p in xs]
    fig, ax = plt.subplots(figsize=(9.6, 5.4), layout="constrained")
    ax.axhline(0, color=INK, lw=1)
    ax.axvspan(0.55, 1.0, color="#f3f4f6", zorder=0)
    ax.plot(xs, ys, "--s", color=PIPE, lw=1.5, ms=6, zorder=3)
    ax.text(0.775, 111, "global maximum at $Q\\approx0$ for $\\delta=10^{-6}$\n(this is the local one near $Q_{FF}$)", ha="center", va="top", fontsize=11, color=MUTED)
    ax.set(xlim=(0, 1.0), ylim=(-4, 116), xlabel="polarization $P$", ylabel="Re$\\Gamma^{-1}(Q^*,0)-$Re$\\Gamma^{-1}(Q_{FF},0)$  [$10^{-5}$]",
           title="Height of the maximum near $Q_{FF}$, pipeline, $\\delta=10^{-6}$, 2D")
    ax.grid(color=GRID, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    for e in ("png", "pdf"):
        fig.savefig(f"{R}confronto/8_cupola_1e6.{e}", dpi=140)
    print("altezza [1e-5]:", " ".join(f"{p:.2f} {v:.1f}" for p, v in zip(xs, ys)))
    print(f"{R}confronto/8_cupola_1e6.png")
