#!/usr/bin/env python3
"""Matsubara contro pipeline in frequenze reali, stati a convergenza, delta = 1e-6: dove e come differiscono Gamma e Sigma.
Matsubara: stati M<P>w (WMAX 2e5, griglia 56 x 32).  Pipeline: cube finali portate in Matsubara sulla stessa griglia da cubo_a_sk
(da_pipeline/pipe<P>_w.npz), Gamma dalla riga Omega = 0 della tabella finale.  Pin sul massimo in tutti e due: Gamma^-1(Q, 0) = -(delta + Delta(Q)).
Tre figure, una domanda ciascuna:
  10_gamma_1e6:  Delta(Q) = quanto ogni riga sta sotto il pin, e il rapporto |Gamma_M| / |Gamma_pipe| = (delta + Delta_pipe) / (delta + Delta_M)
  11_sigma_kF_1e6: W = -Im Sigma(kF, iw) e R = Re Sigma(kF, iw) - Re Sigma(kF, 0), rapporto Matsubara / pipeline
  12_disp_1e6:   D(k, 0) = Re Sigma(k, 0) - Sigma(kF, 0), rapporto Matsubara / pipeline
Uso (radice di SLIM): python3 test/integration_audit/schede/confronto_1e6.py    Figure in out/report_20261103/mini_sct/confronto/."""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "out/report_20261103/mini_sct"
OUT = f"{R}/confronto"
DELTA = 1e-6
PS = (0.20, 0.65, 0.70, 0.75, 0.80, 0.85)
TAB = {0.65: "P0p65_v30L", 0.70: "P0p70_v30L", 0.75: "P0p75_v30L", 0.80: "P0p80_v30L", 0.85: "P0p85_cvugtO"}
NON_FINALE = {0.85}      # copia locale di M0.85w prima della fine (D 1.459 contro 1.408 del quadro)
# rampa sequenziale in P, chiaro -> scuro
COL = dict(zip(PS, ("#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c", "#08306b")))
INK, MUTED, GRID, PIPE = "#1f2430", "#6b7280", "#e5e7eb", "#6b7280"
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 12.5, "axes.titlecolor": INK})


def nome(P):
    return f"P = {P:.2f}" + (" (M not final)" if P in NON_FINALE else "")


def stati(P):
    return np.load(f"{R}/M{P:.2f}w.npz"), np.load(f"{R}/da_pipeline/pipe{P:.2f}_w.npz")


def kf(P, s):
    return np.sqrt(1 + P if s == "u" else 1 - P)


def a_kf(z, P, s):
    j = int(np.argmin(np.abs(z["k" + s] - kf(P, s))))
    return z["d" + s][:, j]


def gamma(P):
    """Delta(Q) [1e-5] sotto il pin, Matsubara e pipeline, su Q/Q_FF."""
    zm, _ = stati(P)
    o = np.argsort(zm["xs"])
    xm, pm = np.asarray(zm["xs"])[o], np.asarray(zm["p0"])[o]
    fs = sorted(glob.glob(f"out/cluster/{TAB[P]}/iter*/pairbuild/pair/pair_gamma_table.npz"))
    z = np.load(fs[-1], allow_pickle=True)
    q, w = np.asarray(z["q"]), np.asarray(z["omega"])
    r = np.asarray(z["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
    o = np.argsort(q)
    q, r = q[o], r[o]
    qff = kf(P, "u") - kf(P, "d")
    return (xm, pm.max() - pm), (q / qff, 1e5 * (r.max() - r)), q[int(np.argmax(r))] / qff


def finisci(fig, ax, titolo):
    fig.suptitle(titolo, color=INK, fontsize=14, fontweight="bold")
    for a in np.atleast_1d(ax).flat:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color=GRID, lw=0.7)


def salva(fig, n):
    os.makedirs(OUT, exist_ok=True)
    for e in ("png", "pdf"):
        fig.savefig(f"{OUT}/{n}.{e}", dpi=140)
    plt.close(fig)
    print(f"{OUT}/{n}.png")


# ---------- 1: Gamma ----------
PG = [P for P in PS if P in TAB]
fig, ax = plt.subplots(2, len(PG), figsize=(17, 7.8), layout="constrained", sharex=True)
print("Delta sotto il pin [1e-5] a Q/Q_FF 0, .3, .6, .9, 1, 1.05: Matsubara | pipeline;  rapporto |Gamma_M|/|Gamma_p|")
for j, P in enumerate(PG):
    (xm, dm), (xp, dp), xmaxp = gamma(P)
    a, b = ax[0, j], ax[1, j]
    a.plot(xp, dp, "--", color=PIPE, lw=1.5, label="pipeline (real freq.)")
    a.plot(xm, dm, "-", color=COL[P], lw=2.2, label="Matsubara")
    a.plot([xmaxp], [0], "v", color=PIPE, ms=7, clip_on=False)
    a.set(xlim=(0, 1.3), ylim=(0, 30), title=nome(P))
    xx = np.linspace(0, 1.3, 1300)
    rap = (DELTA + 1e-5 * np.interp(xx, xp, dp)) / (DELTA + 1e-5 * np.interp(xx, xm, dm))
    b.semilogy(xx, rap, "-", color=COL[P], lw=2.0)
    b.axhline(1, color=INK, lw=0.9)
    b.set(ylim=(0.3, 200), xlabel="$Q/Q_{FF}$")
    for c in (a, b):
        c.axvline(1, color=INK, lw=0.8, ls=":")
    s = " ".join(f"{x}:{np.interp(x, xm, dm):.1f}|{np.interp(x, xp, dp):.1f}" for x in (0, 0.3, 0.6, 0.9, 1.0, 1.05))
    print(f"  {P:.2f}  {s}   rapporto a 0, .3, .6, 1: " + " ".join(f"{np.interp(x, xx, rap):.1f}" for x in (0, 0.3, 0.6, 1.0)) + f"  max pipeline a {xmaxp:.3f}")
ax[0, 0].set_ylabel("$\\Delta(Q)$: distance below the pin  [$10^{-5}$]\n$\\mathrm{Re}\\,\\Gamma^{-1}(Q,0) = -(\\delta+\\Delta)$")
ax[1, 0].set_ylabel("$|\\Gamma_{\\mathrm{Mats}}(Q,0)|\\,/\\,|\\Gamma_{\\mathrm{pipe}}(Q,0)|$")
ax[0, 0].legend(frameon=False, loc="upper left", fontsize=11)
ax[0, 0].text(0.02, 0.62, "$\\blacktriangledown$ = pipeline pin row", transform=ax[0, 0].transAxes, color=PIPE, fontsize=10.5)
finisci(fig, ax, "$\\Gamma(Q,0)$ at convergence, $\\delta=10^{-6}$: Matsubara vs real-frequency pipeline")
salva(fig, "10_gamma_1e6")

# ---------- 2: Sigma a kF ----------
FUNZ = (("u", "W", "$W_\\uparrow = -\\mathrm{Im}\\,\\Sigma_\\uparrow(k_F,i\\omega)$"), ("d", "W", "$W_\\downarrow = -\\mathrm{Im}\\,\\Sigma_\\downarrow(k_F,i\\omega)$"),
        ("u", "R", "$R_\\uparrow = \\mathrm{Re}\\,\\Sigma_\\uparrow(k_F,i\\omega)-\\mathrm{Re}\\,\\Sigma_\\uparrow(k_F,0)$"),
        ("d", "R", "$R_\\downarrow = \\mathrm{Re}\\,\\Sigma_\\downarrow(k_F,i\\omega)-\\mathrm{Re}\\,\\Sigma_\\downarrow(k_F,0)$"))
fig, ax = plt.subplots(2, 2, figsize=(14, 9), layout="constrained", sharex=True)
print("\nSigma a kF, Matsubara/pipeline a w = 1e-3, 1e-2, .1, 1, 10, 100")
for a, (s, f, tit) in zip(ax.flat, FUNZ):
    for P in PS:
        zm, zp = stati(P)
        wt = zm["wt"]
        m, p = a_kf(zm, P, s), a_kf(zp, P, s)
        ym, yp = (-m.imag, -p.imag) if f == "W" else (m.real, p.real)
        r = ym / np.interp(np.log(wt), np.log(zp["wt"]), yp)
        a.semilogx(wt, r, "-", color=COL[P], lw=2.0, label=nome(P))
        print(f"  {f}{s} {P:.2f}: " + " ".join(f"{np.interp(np.log(w), np.log(wt), r):.2f}" for w in (1e-3, 1e-2, 0.1, 1, 10, 100)))
    a.axhline(1, color=INK, lw=0.9)
    a.set(xlim=(1e-4, 200), ylim=(0, 2.5) if f == "W" else (0, 3), title=tit, ylabel="Matsubara / pipeline")
for a in ax[1]:
    a.set_xlabel("$\\omega$")
ax[0, 0].legend(frameon=False, loc="upper right", fontsize=10.5, ncol=2)
finisci(fig, ax, "$\\Sigma$ at $k_F$ at convergence, $\\delta=10^{-6}$: Matsubara / real-frequency pipeline")
salva(fig, "11_sigma_kF_1e6")

# ---------- 3: dispersione ----------
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
print("\nD(k, 0), Matsubara/pipeline a k - kF = -.3, -.1, -.01, .01, .1, .3, 1, 3")
for a, s, lab in ((ax[0], "u", "$\\uparrow$"), (ax[1], "d", "$\\downarrow$")):
    for P in PS:
        zm, zp = stati(P)
        x = zm["k" + s] - kf(P, s)
        ym = zm["d0" + s].real
        yp = np.interp(zm["k" + s], zp["k" + s], zp["d0" + s].real)
        ok = np.abs(x) > 2e-3
        r = ym[ok] / yp[ok]
        a.plot(x[ok], r, "-", color=COL[P], lw=2.0, label=nome(P))
        print(f"  {s} {P:.2f}: " + " ".join(f"{np.interp(v, x[ok], r):.2f}" for v in (-0.3, -0.1, -0.01, 0.01, 0.1, 0.3, 1, 3)))
    a.axhline(1, color=INK, lw=0.9)
    a.axvline(0, color=INK, lw=0.8, ls=":")
    a.set(xlim=(-0.8 if s == "d" else -1.2, 3), ylim=(0.4, 1.8), xlabel="$k-k_F$", title=f"{lab}: $D(k,0)=\\mathrm{{Re}}\\,\\Sigma(k,0)-\\Sigma(k_F,0)$",
          ylabel="Matsubara / pipeline")
ax[0].legend(frameon=False, loc="upper right", fontsize=10.5, ncol=2)
finisci(fig, ax, "Static dispersion at convergence, $\\delta=10^{-6}$: Matsubara / real-frequency pipeline")
salva(fig, "12_disp_1e6")
