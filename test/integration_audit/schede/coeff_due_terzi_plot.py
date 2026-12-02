#!/usr/bin/env python3
"""Coefficiente della legge |w|^(2/3) a kF, P = 0.10 e 0.50, nella finestra giusta di ciascuna curva.
Finestra = l'intervallo continuo piu' largo (in decadi) in cui l'esponente locale d ln f / d ln w (retta mobile su +-0.25 decadi)
sta in 2/3 +- TOL, con w <= WMAX (fuori la coda ultravioletta).  Li' C = media geometrica di f / |w|^(2/3) (2/3 fisso), piu' fit libero.
Se la finestra e' stretta (< ~0.7 decadi) e' solo il passaggio dell'esponente per 2/3, non una legge.
Colonne: asse reale up, dn (-ImS(kF, w) dalle cube; pieno w > 0, tratteggiato w < 0); asse immaginario up, dn (W = -Im Sigma(kF, iw):
pipeline = trasformata spettrale delle righe della cuba, Matsubara = stato M<P>w, interpolato in log-log sui nodi wt).
Per ogni P tre righe: funzione, rapporto f / |w|^(2/3), esponente locale (fascia = 2/3 +- TOL).
Uso (radice di SLIM): python3 test/integration_audit/schede/coeff_due_terzi_plot.py"""
import glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path[:0] = ["test"]
from static_gamma import sigma_iw_rows, load_cube

R = "out/report_20261103/mini_sct/"
OUT = "out/report_20261110/coeff_due_terzi"
BLU, ARA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f2430", "#6b7280", "#e5e7eb"
BLU_D, ARA_D = "#123f7a", "#8f3510"
CASI = [(0.10, "P0p10_d1e6x", 8, "P0p10_L6tT", 2, "M0.10w"), (0.50, "P0p50_v30L", 16, None, None, "M0.50w")]
TOL, WMAX, HALF = 0.10, 0.03, 0.25
WR = np.geomspace(1e-6, 3.0, 400)
WI = np.geomspace(1e-7, 200.0, 300)


def gamma52(P):
    return (2 * P) ** (4 / 3) / (np.sqrt(3) * 2 ** (1 / 3) * np.sqrt(1 - P * P))


def a_kf(run, it, sp, mu):
    cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{sp}*.npz")[0])
    k = cb["k"]
    re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(k.size)])
    e = k * k - mu + re0 - cb["sigma0"]
    i = np.flatnonzero(np.diff(np.sign(e)) != 0)
    j = i[np.argmin(np.abs(k[i] - np.sqrt(mu)))]
    kf = k[j] - e[j] * (k[j + 1] - k[j]) / (e[j + 1] - e[j])
    t = (kf - k[j]) / (k[j + 1] - k[j])
    ims = lambda x: (1 - t) * np.interp(x, cb["w"][j], cb["ImS"][j]) + t * np.interp(x, cb["w"][j + 1], cb["ImS"][j + 1])
    S = sigma_iw_rows(cb["w"][j:j + 2], cb["ImS"][j:j + 2], WI)
    return -ims(WR), -ims(-WR), -((1 - t) * S[0] + t * S[1]).imag


def a_loc(w, y):
    lw, ly = np.log10(w), np.log10(np.maximum(y, 1e-300))
    a = np.full(w.size, np.nan)
    for i, x in enumerate(lw):
        m = np.abs(lw - x) <= HALF
        if m.sum() >= 3:
            a[i] = np.polyfit(lw[m], ly[m], 1)[0]
    return a


def finestra(w, y):
    a = a_loc(w, y)
    ok = (np.abs(a - 2 / 3) <= TOL) & (w <= WMAX) & (y > 0)
    best, i = None, 0
    while i < w.size:
        if ok[i]:
            j = i
            while j + 1 < w.size and ok[j + 1]:
                j += 1
            dec = np.log10(w[j] / w[i])
            if best is None or dec > best[2]:
                best = (i, j, dec)
            i = j + 1
        else:
            i += 1
    out = dict(aloc=a)
    if best is None:
        return out
    i, j, dec = best
    s = slice(i, j + 1)
    r = y[s] / w[s] ** (2 / 3)
    aa, bb = np.polyfit(np.log(w[s]), np.log(y[s]), 1)
    out.update(lo=w[i], hi=w[j], dec=dec, c=float(np.exp(np.mean(np.log(r)))), var=(r.max() / r.min() - 1) / 2, a=aa, A=np.exp(bb))
    return out


def scrivi(f):
    if "c" not in f:
        return "nessuna finestra"
    return f"[{f['lo']:.1e}, {f['hi']:.1e}] {f['dec']:.1f} dec: C {f['c']:.3g} (±{100 * f['var']:.0f}%), libero a {f['a']:.2f}"


def disegna(af, ar, ae, w, y, f, col, ls, lab, colfit):
    af.plot(w, y, color=col, lw=2 if col != MUTED else 1, ls=ls, zorder=3, label=lab)
    ar.plot(w, y / w ** (2 / 3), color=col, lw=2 if col != MUTED else 1, ls=ls, zorder=3)
    ae.plot(w, f["aloc"], color=col, lw=1.8 if col != MUTED else 1, ls=ls, zorder=3)
    if "c" in f and colfit:
        x = np.geomspace(f["lo"], f["hi"], 20)
        af.plot(x, f["c"] * x ** (2 / 3), color=colfit, lw=3, alpha=0.75, zorder=5, solid_capstyle="butt")
        ar.plot(x, np.full_like(x, f["c"]), color=colfit, lw=3, alpha=0.75, zorder=5, solid_capstyle="butt")
        ae.plot(x, np.full_like(x, 2 / 3), color=colfit, lw=4, alpha=0.75, zorder=5, solid_capstyle="butt")


plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlesize": 10.5, "axes.titlecolor": INK, "axes.titlelocation": "left"})
fig, ax = plt.subplots(6, 4, figsize=(20, 21), layout="constrained", sharex="col", gridspec_kw=dict(height_ratios=[1.25, 0.9, 0.75] * 2))
righe = []
for ip, (P, run, it, run2, it2, mst) in enumerate(CASI):
    z = np.load(f"{R}{mst}.npz")
    nk = (z["ku"].size - 1) // 2
    g = gamma52(P)
    wm = WI[(WI >= z["wt"][0]) & (WI <= z["wt"][-1])]
    for col, (sp, cz, mu) in enumerate((("up", "du", 1 + P), ("down", "dd", 1 - P))):
        s = "↑" if sp == "up" else "↓"
        yp, ym, Wp = a_kf(run, it, sp, mu)
        Wm = np.exp(np.interp(np.log(wm), np.log(z["wt"]), np.log(np.maximum(-z[cz][:, nk].imag, 1e-300))))
        aR, rR, eR = ax[3 * ip, col], ax[3 * ip + 1, col], ax[3 * ip + 2, col]
        aI, rI, eI = ax[3 * ip, col + 2], ax[3 * ip + 1, col + 2], ax[3 * ip + 2, col + 2]
        testi_R, testi_I = [], []
        if run2:
            y2p, y2m, W2 = a_kf(run2, it2, sp, mu)
            f = finestra(WR, y2p)
            disegna(aR, rR, eR, WR, y2p, f, MUTED, "-", f"{run2[6:]} it{it2} (pin a ΔkF), ω > 0", None)
            righe.append((P, s, f"reale {run2[6:]} w>0", f))
            f = finestra(WI, W2)
            disegna(aI, rI, eI, WI, W2, f, MUTED, "-", f"pipeline {run2[6:]} it{it2} (pin a ΔkF)", None)
            righe.append((P, s, f"immag {run2[6:]}", f))
        for y, ls, lab in ((yp, "-", f"{run[6:]} it{it}, ω > 0"), (ym, "--", "ω < 0")):
            f = finestra(WR, y)
            disegna(aR, rR, eR, WR, y, f, BLU, ls, lab, INK)
            testi_R.append((INK, f"ω {'>' if ls == '-' else '<'} 0: " + scrivi(f)))
            righe.append((P, s, f"reale {run[6:]} w{'>' if ls == '-' else '<'}0", f))
        for w, y, c, cd, lab in ((WI, Wp, BLU, BLU_D, f"pipeline {run[6:]} it{it}"), (wm, Wm, ARA, ARA_D, f"Matsubara {mst}")):
            f = finestra(w, y)
            disegna(aI, rI, eI, w, y, f, c, "-", lab, cd)
            testi_I.append((cd, lab.split()[0] + ": " + scrivi(f)))
            righe.append((P, s, f"immag {lab.split()[0]}", f))
        for a_, r_, x, gg in ((aR, rR, WR, g / 2), (aI, rI, WI, g)):
            a_.plot(x, gg * x ** (2 / 3), "-.", color=MUTED, lw=1, zorder=1, label=f"Eq. 52 ({gg:.3g})")
            r_.axhline(gg, color=MUTED, lw=1, ls="-.", zorder=1)
        for a_, tt in ((aR, testi_R), (aI, testi_I)):
            for n, (c, t) in enumerate(tt):
                a_.text(0.98, 0.04 + 0.075 * n, t, transform=a_.transAxes, fontsize=8.8, color=c, va="bottom", ha="right")
        for e_ in (eR, eI):
            e_.axhspan(2 / 3 - TOL, 2 / 3 + TOL, color="#f1f5f9", zorder=0)
            e_.axhline(2 / 3, color=MUTED, lw=0.8)
            e_.axhline(0.5, color=MUTED, lw=0.8, ls=":")
            e_.set_ylim(0, 1.3)
            e_.set_yticks([0, 0.5, 2 / 3, 1])
            e_.set_yticklabels(["0", "1/2", "2/3", "1"])
        for a_ in (aR, rR, eR, aI, rI, eI):
            a_.set_xscale("log")
            a_.grid(color=GRID, lw=0.6, which="major")
            a_.spines[["top", "right"]].set_visible(False)
        for a_ in (aR, rR, aI, rI):
            a_.set_yscale("log")
        aR.set_title(f"P = {P:.2f}, {s}, asse reale: −Im Σ(kF, ω)")
        aI.set_title(f"P = {P:.2f}, {s}, asse immaginario: W(kF, iω)")
        for a_, t in ((rR, "rapporto −Im Σ / |ω|^(2/3)"), (rI, "rapporto W / ω^(2/3)"), (eR, "esponente locale"), (eI, "esponente locale")):
            a_.set_title(t, fontsize=9.5, color=MUTED)
        aR.set_xlim(1e-6, 3)
        aI.set_xlim(1e-7, 200)
        if col == 0:
            aR.legend(frameon=False, fontsize=8.5, loc="upper left")
            aI.legend(frameon=False, fontsize=8.5, loc="upper left")
for a_ in ax[-1]:
    a_.set_xlabel("|ω|  (unità E_F)")
fig.suptitle(f"C della legge |ω|^(2/3) a kF nella finestra di ciascuna curva = intervallo piu' largo con esponente locale in 2/3 ± {TOL:g} (ω ≤ {WMAX:g});\n"
             "tratto spesso = C ω^(2/3) sulla finestra; tratto-punto grigio = Eq. 52 MSCT; grigio sottile a P = 0.10 = L6tT it2. "
             "Q*/ΔkF: d1e6x 1.015, M0.10w 1.024, v30L 1.000, M0.50w 1.015 (piatta). δ = 1e-6.", color=INK, fontsize=11.5, x=0.01, ha="left")
for e in ("png", "pdf"):
    fig.savefig(f"{OUT}.{e}", dpi=100)
with open(f"{OUT}_finestre.txt", "w") as fo:
    for P, s, nome, f in righe:
        l = f"P {P:.2f} {s} {nome:22s} {scrivi(f)}"
        print(l)
        fo.write(l + "\n")
print(OUT + ".png")
