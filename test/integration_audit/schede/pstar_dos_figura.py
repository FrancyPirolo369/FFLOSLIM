#!/usr/bin/env python3
"""Figura di lavoro per p* (2 dic 2026): N_sigma(nu) vicino a nu = 0 per le due serie a coupling fisso, con il minimo (pallino) e il
massimo che lo precede da nu < 0 (triangolo), e contro P le due misure: D = 1 - N_min/N_L (Mulkerin-Liu-Hu 2020: pseudogap se D >= 25%)
e prominenza del minimo locale / N_min (Pini-Pieri-Strinati 2019: T* dove il minimo sparisce).  Usa pstar_dos.py.
Uso (da X_FFLO_SLIM): python3 test/integration_audit/schede/pstar_dos_figura.py"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pstar_dos import D, OUT, SERIE, buca, rumore, p_soglia, SOGLIA

SIG = 0.004          # lisciatura della figura (in piu' dell'allargamento 0.002); i numeri con sig 0 sono nel testo
PC = {"pkA": (0.385, 0.40), "gm150": (0.186, 0.195)}
os.makedirs(OUT, exist_ok=True)
fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), constrained_layout=True)
for r, (fam, tit, Ps) in enumerate(SERIE):
    cmap = plt.get_cmap("viridis")
    col = {P: cmap(0.9 * i / max(1, len(Ps) - 1)) for i, P in enumerate(Ps)}
    mis = {s: {k: [] for k in ("D0", "Ds", "pr0", "prs", "rum")} for s in ("up", "dn")}
    for P in Ps:
        z = np.load(f"{D}P{P:.2f}".replace(".", "p") + f"_{fam}.npz")
        nu = z["nu"]
        for c, s in enumerate(("up", "dn")):
            N = z["N_" + s]
            b0, bs = buca(nu, N, 0.0), buca(nu, N, SIG)
            mis[s]["D0"].append(b0.get("D", 0.0)); mis[s]["Ds"].append(bs.get("D", 0.0))
            mis[s]["pr0"].append(b0.get("prom", 0.0)); mis[s]["prs"].append(bs.get("prom", 0.0))
            mis[s]["rum"].append(rumore(nu, N))
            a = ax[r, c]
            m = np.abs(nu) <= 0.3
            a.plot(nu[m], N[m], color=col[P], lw=0.6, alpha=0.35)
            a.plot(nu[m], bs["Ns"][m], color=col[P], lw=1.3, label=f"p {P:.2f}")
            if bs["ok"]:
                a.plot(bs["nu_min"], bs["N_min"], "o", ms=5, mfc=col[P], mec="k", mew=0.6)
                a.plot(bs["nu_L"], bs["N_L"], "v", ms=6, mfc=col[P], mec="k", mew=0.6)
    for c, s in enumerate(("up", "dn")):
        a = ax[r, c]
        a.axvline(0, color="0.6", lw=0.6, ls=":")
        a.set_xlim(-0.3, 0.3)
        a.set_xlabel(r"$\omega/E_F$")
        a.set_ylabel(r"$N_{\uparrow}(\omega)$" if s == "up" else r"$N_{\downarrow}(\omega)$")
        a.set_title(f"{tit}: {'maggioritario' if s == 'up' else 'minoritario'}  (sottile: allargamento 0.002; spessa: + gaussiana {SIG})",
                    fontsize=9)
        a.legend(fontsize=7, ncol=2, loc="lower right" if s == "up" else "lower left")
    a = ax[r, 2]
    cs = {"up": "C3", "dn": "C0"}
    testo = []
    for s in ("up", "dn"):
        mm = mis[s]
        a.plot(Ps, mm["D0"], "o-", color=cs[s], lw=1.6, label=f"{s}: D = 1 - N_min/N_L")
        a.plot(Ps, mm["Ds"], "o-", color=cs[s], lw=0.8, alpha=0.45)
        a.plot(Ps, mm["prs"], "s--", color=cs[s], lw=1.4, mfc="white", label=f"{s}: prominenza del minimo / N_min (gauss. {SIG})")
        a.fill_between(Ps, 0, 3 * np.array(mm["rum"]), color=cs[s], alpha=0.12, lw=0)
        p25 = p_soglia(Ps, mm["D0"], SOGLIA)
        testo.append(f"{s}: p*(D=25%) = " + (f"{p25:.3f}" if p25 else f"< {Ps[0]:.2f}"))
    a.axhline(SOGLIA, color="k", lw=0.8, ls="--")
    a.text(Ps[-1], SOGLIA + 0.01, "25%", ha="right", va="bottom", fontsize=8)
    a.axvspan(*PC[fam], color="0.85", lw=0)
    a.text(np.mean(PC[fam]), 0.62, r"$p_c$", ha="center", fontsize=9)
    a.set_xlim(PC[fam][0] - 0.01, Ps[-1] + 0.01)
    a.set_ylim(0, 0.7)
    a.set_xlabel("p")
    a.set_title(f"{tit}: profondita' della buca a omega ~ 0 (fascia = 3 x rumore dei denti)", fontsize=9)
    a.text(0.98, 0.97, "\n".join(testo), transform=a.transAxes, ha="right", va="top", fontsize=8.5,
           bbox=dict(fc="white", ec="0.7"))
    a.legend(fontsize=7, loc="center right")
fig.savefig(OUT + "pstar_dos.png", dpi=130)
print(OUT + "pstar_dos.png")
