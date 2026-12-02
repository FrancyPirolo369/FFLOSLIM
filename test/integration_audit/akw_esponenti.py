#!/usr/bin/env python3
"""Esponente di A_sigma(k, w) a piccole |w| (30 nov 2026, utente): al punto critico ci si aspetta A(kF, w) ~ |w|^(-1/2) (Pini 2023
Eq. 15, Sigma ~ sqrt(w)) e, a k != kF per |w| piu' piccolo della scala di quasiparticella, A(k, w) ~ |ImSigma| / xi^2 ~ |w|^(+1/2).
A SENZA allargamento (g = 0): A = (1/pi) |ImS| / ((w - (k^2 - mu) - (ReS - sigma0))^2 + ImS^2), Sigma dalle righe della cuba
interpolata in k (come figura_paper._akw).  Esponente locale d ln A / d ln|w| (retta mobile su +-0.25 decadi), w > 0 e w < 0, e
fit a potenza nelle finestre [1e-4, 1e-3] e [1e-3, 1e-2].  Stati: P0p40_L6tM it17 (critico, g_c 0.113), P0p20_L6tM it5 (critico,
g_c -1.41), P0p20_gm150 it23 (g -1.50, normale a d 1.9e-4).
Uso (da X_FFLO_SLIM): FFLO_pristinee/.venv/bin/python3 test/integration_audit/akw_esponenti.py"""
import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("OUT", "../Akw_pc_20261130_esponenti")
XK = [0.0, 0.5, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]
W = np.geomspace(1e-6, 1.0, 1201)
STATI = [("P0p40_L6tM", 0.40, 17, "critico p_c 0.40, g_c +0.113"), ("P0p20_L6tM", 0.20, 5, "critico p_c 0.20, g_c -1.41"),
         ("P0p20_gm150", 0.20, 23, "P 0.20, g -1.50 (normale, d 1.9e-4)")]
G = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])


def akw0(path, kk, nu):
    c = np.load(path, allow_pickle=True)
    k, wr, re_, im_ = c["k"], c["w"], c["ReS"], c["ImS"]
    mu = float(c["mu_dn"] if "spindown" in os.path.basename(path) else c["mu_up"])
    s0 = float(c["sigma0"])
    keep = k <= kk.max() + 0.3
    k, wr, re_, im_ = k[keep], wr[keep], re_[keep], im_[keep]
    reW = np.array([np.interp(nu, wr[i], re_[i]) for i in range(k.size)])
    imW = np.array([np.interp(nu, wr[i], im_[i]) for i in range(k.size)])
    reK = np.array([np.interp(kk, k, reW[:, j]) for j in range(nu.size)]).T
    imK = np.abs(np.array([np.interp(kk, k, imW[:, j]) for j in range(nu.size)]).T)
    return (1 / np.pi) * imK / ((nu[None, :] - (kk[:, None] ** 2 - mu) - (reK - s0)) ** 2 + imK ** 2), imK


def eloc(w, y):
    lw, ly = np.log10(w), np.log10(np.maximum(y, 1e-300))
    return np.array([np.polyfit(lw[m], ly[m], 1)[0] for m in (np.abs(lw[:, None] - lw[None, :]) <= 0.25)])


def fit(w, y, lo, hi):
    m = (w >= lo) & (w <= hi) & (y > 0)
    return np.polyfit(np.log(w[m]), np.log(y[m]), 1)[0]


os.makedirs(OUT, exist_ok=True)
righe = []
fig, ax = plt.subplots(len(STATI), 2, figsize=(14, 4.2 * len(STATI)), layout="constrained", sharex=True)
cols = plt.get_cmap("viridis")(np.linspace(0.0, 0.92, len(XK)))
for i, (run, P, it, tit) in enumerate(STATI):
    for j, (spec, spin, mu0) in enumerate((("up", "spinup", 1 + P), ("dn", "spindown", 1 - P))):
        f = glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_{spin}_iter*.npz")[0]
        kf = np.sqrt(mu0)
        Ap, Sp = akw0(f, kf * np.array(XK), W)
        Am, Sm = akw0(f, kf * np.array(XK), -W)
        a = ax[i, j]
        for n, x in enumerate(XK):
            ep, em = eloc(W, Ap[n]), eloc(W, Am[n])
            a.plot(W, ep, color=cols[n], lw=1.6, label=f"k/kF$_σ$ = {x:g}")
            a.plot(W, em, color=cols[n], lw=1.2, ls="--")
            fits = [fit(W, A_[n], lo, hi) for A_ in (Ap, Am) for lo, hi in ((1e-4, 1e-3), (1e-3, 1e-2))]
            righe.append((tit, spec, x, np.interp(np.log(G), np.log(W), ep), np.interp(np.log(G), np.log(W), em), fits))
        es = eloc(W, Sp[XK.index(1.0)])
        a.plot(W, es, color="#eb6834", lw=2.2, ls=":", label="ImΣ(kF, ω>0)")
        for y0 in (-0.5, 0.5):
            a.axhline(y0, color="#1f2430", lw=0.9, ls=":")
        a.set(xscale="log", ylim=(-1.6, 2.6), xlim=(1e-6, 1))
        a.set_title(f"{tit}: A$_{{{'↑' if spec == 'up' else '↓'}}}$(k, ω), esponente locale (pieno ω>0, tratteggio ω<0)", fontsize=10.5, loc="left")
        a.grid(color="#e5e7eb", lw=0.6)
        a.spines[["top", "right"]].set_visible(False)
        if i == len(STATI) - 1:
            a.set_xlabel("|ω| / E_F")
        if j == 0:
            a.set_ylabel("d ln A / d ln|ω|")
        if i == 0 and j == 1:
            a.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper left")
fig.suptitle("Esponente di A(k, ω) senza allargamento: atteso −1/2 a k = kF e +1/2 a k ≠ kF per |ω| sotto la scala di quasiparticella (Pini 2023, Eq. 15)",
             fontsize=12, x=0.01, ha="left")
fig.savefig(f"{OUT}/Akw_esponenti.png", dpi=130)
with open(f"{OUT}/Akw_esponenti.txt", "w") as fo:
    fo.write("# esponente locale d ln A/d ln|w| di A(k, w) senza allargamento, w > 0 | w < 0, a |w| = " + " ".join(f"{g:.0e}" for g in G) +
             "; fit a potenza su [1e-4,1e-3] e [1e-3,1e-2] per w>0 e w<0\n")
    for tit, spec, x, ep, em, fits in righe:
        fo.write(f"{tit:38s} {spec} k/kF {x:4.2f}: w>0 " + " ".join(f"{v:+5.2f}" for v in ep) + " | w<0 " + " ".join(f"{v:+5.2f}" for v in em)
                 + " | fit w>0 " + " ".join(f"{v:+.2f}" for v in fits[:2]) + "  w<0 " + " ".join(f"{v:+.2f}" for v in fits[2:]) + "\n")
print(open(f"{OUT}/Akw_esponenti.txt").read())
