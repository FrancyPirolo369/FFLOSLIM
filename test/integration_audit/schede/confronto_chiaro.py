#!/usr/bin/env python3
"""New Matsubara points (M<P>, corrected Sigma) against old ones (SK<P>_max) and the real-frequency pipeline, in four figures with one question each:
  1_regamma:     ReGamma^-1(Q, 0) relative to Q_FF
  2_sigma_kF:    W and R at kF, linear y
  3_sigma_ratio: the same grid as 2, as ratios new/old and new/pipeline
  4_dispersion:  ReSigma(k, 0) - Sigma(kF, 0)
Run from the SLIM root: python3 test/integration_audit/schede/confronto_chiaro.py   Figures in out/report_20261103/mini_sct/confronto/."""
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from confronta_mats import R, RUN, g_da, righe, stato_pipeline

OUT = f"{R}/confronto"
SIGMA_P = ("0.20", "0.65", "0.75")          # stopped points, the only ones whose Sigma is final
# P, x range, y range, right edge of the box with the maxima (axes units), placed where no curve passes
GAMMA_P = (("0.20", (0.98, 1.15), (-30, 95), 0.99), ("0.40", (0.90, 1.20), (-4, 4), 0.99), ("0.65", (0, 1.1), (-8, 6), 0.885), ("0.75", (0, 1.1), (-8, 6), 0.885))
# Fine g not yet pulled to the laptop (quadro of 5 Nov); linea_M.txt wins when it has the value
G_QUADRO = {"0.65": 0.8934}
G_PIPE = {"0.20": -1.412, "0.40": 0.113, "0.65": 0.840, "0.75": 1.148}

NEW, OLD, PIPE, INK, MUTED, GRID = "#2563a8", "#c8551b", "#6b7280", "#1f2430", "#6b7280", "#e5e7eb"
STY = {"new": dict(color=NEW, lw=2.2, ls="-", zorder=4), "old": dict(color=OLD, lw=1.8, ls="-", zorder=3), "pipe": dict(color=PIPE, lw=1.5, ls="--", zorder=2)}
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 12.5, "axes.titlecolor": INK})


def maniglie(*chi):
    nomi = {"new": "new (corrected)", "old": "old (before the tail fix)", "pipe": "real-frequency pipeline"}
    return [Line2D([], [], label=nomi[c], **{k: v for k, v in STY[c].items() if k != "zorder"}) for c in chi]


def rifinisci(fig, titolo, chi=("new", "old", "pipe")):
    # il titolo sta nella legenda: titolo e legenda separati si sovrappongono con constrained layout
    leg = fig.legend(handles=maniglie(*chi), loc="outside upper center", ncol=len(chi), frameon=False, fontsize=12.5, title=titolo,
                     title_fontproperties={"size": 14.5, "weight": "bold"})
    leg.get_title().set_color(INK)
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color=GRID, lw=0.7)


def salva(fig, nome):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{nome}.png", dpi=140)
    fig.savefig(f"{OUT}/{nome}.pdf")
    plt.close(fig)
    print(f"{OUT}/{nome}.png")


def g_str(sP):
    P = float(sP)
    gn = g_da([f"{R}/linea_M.txt"], P)
    gn = G_QUADRO.get(sP, gn) if gn != gn else gn
    gv = g_da([f"{R}/g_SK.txt", f"{R}/linea_SK.txt"], P)
    return gn, gv, G_PIPE.get(sP, float("nan"))


def stati(sP):
    P = float(sP)
    return righe(np.load(f"{R}/M{sP}.npz"), P), righe(np.load(f"{R}/SK{sP}_max.npz"), P), stato_pipeline(P)


def titolo_col(sP):
    gn, gv, gp = g_str(sP)
    return f"P = {sP}\ng: new {gn:+.3f}, old {gv:+.3f}, pipeline {gp:+.3f}"


def gamma_pipe(P):
    """Riga Omega = 0 della tabella della pipeline: la serie a pin sul massimo se e' in locale, altrimenti quella di RUN."""
    for run in (f"P0p{round(P * 100):02d}_L6tM", RUN.get(P, "nessuna")):
        fs = sorted(glob.glob(f"out/cluster/{run}/iter*/pairbuild/pair/pair_gamma_table.npz"))
        if not fs:
            continue
        z = np.load(fs[-1], allow_pickle=True)
        q, w = np.asarray(z["q"]), np.asarray(z["omega"])
        r = np.asarray(z["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
        o = np.argsort(q)
        q, r = q[o], r[o]
        qff = np.sqrt(1 + P) - np.sqrt(1 - P)
        return q / qff, 1e5 * (r - np.interp(qff, q, r)), f"{run.split('_')[1]} it{int(re.search(r'iter(\d+)', fs[-1]).group(1))}"
    return None


def fig_gamma():
    fig, ax = plt.subplots(2, 2, figsize=(13, 8.6), layout="constrained")
    for a, (sP, xl, yl, xbox) in zip(ax.flat, GAMMA_P):
        P = float(sP)
        zn, zv = np.load(f"{R}/M{sP}.npz"), np.load(f"{R}/SK{sP}_max.npz")
        curve = {}
        gp = gamma_pipe(P)
        etichette = {"new": "new", "old": "old"}
        if gp is not None:
            curve["pipe"] = gp[:2]
            etichette["pipe"] = f"pipeline ({gp[2]})"
        for c, z in (("old", zv), ("new", zn)):
            o = np.argsort(z["xs"])
            curve[c] = (np.asarray(z["xs"])[o], np.asarray(z["p0"])[o])
        righe_t = []
        for c in ("new", "old", "pipe"):
            if c not in curve:
                continue
            x, y = curve[c]
            a.plot(x, y, **STY[c])
            k = (x > 0.002) & (x < 1.3)
            i = np.flatnonzero(k)[int(np.argmax(y[k]))]
            righe_t.append(f"{etichette[c]}: {y[i]:+.1f} at {x[i]:.3f}")
        a.axvline(1, color=INK, lw=0.9, ls=":")
        a.axhline(0, color=INK, lw=0.7)
        a.set(xlim=xl, ylim=yl, xlabel="$Q/Q_{FF}$", ylabel="Re$\\Gamma^{-1}(Q,0)$ relative to $Q_{FF}$  [$10^{-5}$]", title=f"P = {sP}")
        a.text(xbox, 0.98, "maximum, at $Q/Q_{FF}$:\n" + "\n".join(righe_t), transform=a.transAxes, ha="right", va="top", fontsize=11, color=INK,
               bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.35"), zorder=6)
    rifinisci(fig, "Re$\\Gamma^{-1}(Q,\\,0)$ at the last iteration")
    salva(fig, "1_regamma")


FUNZ = (("Wu", "$W_\\uparrow(k_F, i\\omega)$"), ("Wd", "$W_\\downarrow(k_F, i\\omega)$"), ("Ru", "$R_\\uparrow(k_F, i\\omega)$"), ("Rd", "$R_\\downarrow(k_F, i\\omega)$"))
WLIM = (1e-3, 200)


def fig_sigma():
    fig, ax = plt.subplots(4, 3, figsize=(14.5, 12.5), layout="constrained", sharex=True)
    for j, sP in enumerate(SIGMA_P):
        rn, rv, rp = stati(sP)
        ax[0, j].set_title(titolo_col(sP))
        for i, (y, nome) in enumerate(FUNZ):
            a = ax[i, j]
            top, bot = 0.0, 0.0
            for c, r_ in (("pipe", rp), ("old", rv), ("new", rn)):
                if r_ is None:
                    continue
                a.semilogx(r_["wt"], r_[y], **STY[c])
                if c != "old":     # old leaves the frame where it is spurious: the axis follows new and pipeline
                    k = (r_["wt"] >= WLIM[0]) & (r_["wt"] <= WLIM[1])
                    top, bot = max(top, r_[y][k].max()), min(bot, r_[y][k].min())
            a.set_xlim(*WLIM)
            a.set_ylim(bot * 1.1 if bot < 0 else 0, top * 1.12)
            a.axhline(0, color=INK, lw=0.6)
            if j == 0:
                a.set_ylabel(nome, fontsize=13)
            if i == 3:
                a.set_xlabel("$\\omega$")
    rifinisci(fig, "Self-energy at $k_F$ on the Matsubara axis ($\\Sigma-\\Sigma(k_F,0)=R-iW$), converged points")
    salva(fig, "2_sigma_kF")


def rapporto(rn, r2, y):
    wn = rn["wt"]
    den = np.interp(np.log(wn), np.log(r2["wt"]), r2[y], left=np.nan, right=np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = rn[y] / den
    # dove il denominatore e' ~ 0 (R -> 0 per costruzione a w piccola) il rapporto non vuol dire nulla
    k = (wn >= WLIM[0]) & (wn <= WLIM[1])
    q[np.abs(den) < 0.02 * np.nanmax(np.abs(den[k]))] = np.nan
    return wn, q


def fig_rapporti():
    fig, ax = plt.subplots(4, 3, figsize=(14.5, 12.5), layout="constrained", sharex=True, sharey=True)
    for j, sP in enumerate(SIGMA_P):
        rn, rv, rp = stati(sP)
        ax[0, j].set_title(titolo_col(sP))
        for i, (y, nome) in enumerate(FUNZ):
            a = ax[i, j]
            a.axhspan(0.9, 1.1, color="#eef2f7", zorder=0)
            a.axhline(1, color=INK, lw=0.9, zorder=1)
            for c, r_ in (("pipe", rp), ("old", rv)):
                if r_ is not None:
                    w, q = rapporto(rn, r_, y)
                    a.semilogx(w, q, **STY[c])
            a.set(xlim=WLIM, ylim=(0, 2))
            if j == 0:
                a.set_ylabel("new / other\n" + nome, fontsize=12.5)
            if i == 3:
                a.set_xlabel("$\\omega$")
    rifinisci(fig, "New $\\Sigma$ divided by the other two (band: within 10%)", chi=("old", "pipe"))
    salva(fig, "3_sigma_ratio")


def fig_dispersione():
    fig, ax = plt.subplots(2, 3, figsize=(14.5, 7.8), layout="constrained")
    for j, sP in enumerate(SIGMA_P):
        rn, rv, rp = stati(sP)
        ax[0, j].set_title(titolo_col(sP))
        for i, (s, nome) in enumerate((("u", "$\\uparrow$"), ("d", "$\\downarrow$"))):
            a = ax[i, j]
            for c, r_ in (("pipe", rp), ("old", rv), ("new", rn)):
                if r_ is not None:
                    a.plot(r_["k" + s], r_["d0" + s], **STY[c])
            a.axvline(0, color=INK, lw=0.7, ls=":")
            a.axhline(0, color=INK, lw=0.6)
            if j == 0:
                a.set_ylabel(f"Re$\\Sigma(k,0)-\\Sigma(k_F,0)$, {nome}", fontsize=12.5)
            if i == 1:
                a.set_xlabel("$k-k_F$")
            # l'asse segue il ramo sopra kF, che e' quello confrontabile
            x, y = rn["k" + s], rn["d0" + s]
            k = x >= -0.2
            a.set_xlim(-0.8, 8.2)
            d = y[k].max() - min(y[k].min(), 0)
            a.set_ylim(min(y[k].min(), 0) - 0.12 * d, y[k].max() + 0.12 * d)
    rifinisci(fig, "Static dispersion, converged points")
    salva(fig, "4_dispersion")


if __name__ == "__main__":
    fig_gamma()
    fig_sigma()
    fig_rapporti()
    fig_dispersione()
