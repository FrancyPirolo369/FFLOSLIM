#!/usr/bin/env python3
"""Re Sigma(k, 0) - Re Sigma(kF, 0) vicino a kF: frequenze reali (cube dell'ultima iterazione) contro Matsubara allo stesso d (20 nov 2026).
N(0) = (1/2)/(1 + lambda0) con lambda0 = pendenza di Re Sigma(k,0) in k^2 a kF, calcolato nei due codici con la STESSA finestra
|k - kF| < LAM_DK (default 3e-3, come sct_poli.Stato).  Riga per P, colonne: minoritario, maggioritario (larga), maggioritario (zoom).
Uso (radice di SLIM): python3 test/integration_audit/sigma_statica_rf.py OUT.png P:RUN_DIR:STATO_MATSUBARA.npz [...]"""
import glob
import math
import os
import sys

for k_, v_ in dict(KR="32", NKT="44", QMAX="60", NQH="20", WT_MAX="2000", NWT="70").items():
    os.environ.setdefault(k_, v_)
sys.path.insert(0, "test/integration_audit")
import numpy as np                                                  # noqa: E402
import matplotlib as mpl                                            # noqa: E402
mpl.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
import sct_radiale as sr                                            # noqa: E402
import sct_poli as sp                                               # noqa: E402

mpl.rcParams.update({"font.size": 10, "legend.fontsize": 8.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False})
LAM_DK = float(os.environ.get("LAM_DK", "3e-3"))
C_RF, C_M = "#1c7ed6", "#e8590c"
OUT, casi = sys.argv[1], [a.split(":") for a in sys.argv[2:]]


def rf(run, spin):
    f = sorted(glob.glob(f"{run}/iter*/next_cubes/A_komega_spin{spin}_iter*.npz"))[-1]
    z = np.load(f, allow_pickle=True)
    k, W, RS = z["k"], z["w"], z["ReS"]
    mu = float(z["mu_up"] if spin == "up" else z["mu_dn"])
    r0 = np.array([np.interp(0.0, W[i], RS[i]) for i in range(len(k))]) - float(z["sigma0"])
    h = k ** 2 + r0 - mu
    j = np.flatnonzero(np.sign(h[:-1]) != np.sign(h[1:]))
    j = j[np.argmin(abs(k[j] - math.sqrt(mu)))]
    kf = k[j] - h[j] * (k[j + 1] - k[j]) / (h[j + 1] - h[j])
    rkf = np.interp(kf, k, r0)
    sel = np.abs(k - kf) < LAM_DK
    lam = float(np.polyfit(k[sel] ** 2 - kf ** 2, r0[sel], 1)[0]) if sel.sum() >= 2 else np.nan
    return dict(k=k / kf, s=r0 - rkf, lam=lam, it=f.split("/")[-3], kf=kf)


def mats(fm, P, spin):
    z = np.load(fm)
    kf = math.sqrt(1 + P) if spin == "up" else math.sqrt(1 - P)
    t = sr.riporta(z["wt"], z["ku" if spin == "up" else "kd"], z["du" if spin == "up" else "dd"],
                   z["d0u" if spin == "up" else "d0d"], kf)
    st = sp.Stato(t, kf)
    return dict(k=t["k"] / kf, s=t["d0"].real - float(st.d0(kf)), lam=st.lam0, kf=kf)


fig, ax = plt.subplots(len(casi), 3, figsize=(15, 3.6 * len(casi)), layout="constrained", squeeze=False)
for i, (Ps, run, fm) in enumerate(casi):
    P = float(Ps)
    for j, (spin, nome, lim) in enumerate((("down", "minoritario", 1.0), ("up", "maggioritario", 1.0), ("up", "maggioritario, zoom", 0.05))):
        a, r, m = ax[i, j], rf(run, spin), mats(fm, P, "up" if spin == "up" else "dn")
        for x, c, lab in ((r, C_RF, f"freq. reali {os.path.basename(run.rstrip('/'))} {r['it']}"), (m, C_M, f"Matsubara {os.path.basename(fm)[:-4]}")):
            n0 = 0.5 / (1 + x["lam"])
            a.plot(x["k"], x["s"], color=c, lw=1.6, label=f"{lab}: lambda0 {x['lam']:.3f}, N(0) {n0:.3f}")
        a.axvline(1.0, color="#999", lw=0.8, ls=":")
        a.axhline(0.0, color="#999", lw=0.8, ls=":")
        a.set_xlim(1 - lim, 1 + lim)
        sel = (m["k"] > 1 - lim) & (m["k"] < 1 + lim)
        if sel.any():
            lo, hi = m["s"][sel].min(), m["s"][sel].max()
            pad = 0.25 * (hi - lo + 1e-6)
            a.set_ylim(lo - pad, hi + pad)
        a.set_xlabel(r"$k/k_F$")
        a.set_ylabel(r"Re$\,\Sigma(k,0)-$Re$\,\Sigma(k_F,0)$")
        a.set_title(f"P {P:g}, {nome}", loc="left", fontsize=10)
        a.legend(loc="upper left")
        print(f"P {P:g} {spin:4s}: lambda0 rf {r['lam']:+.4f} (N0 {0.5 / (1 + r['lam']):.3f})   Matsubara {m['lam']:+.4f} "
              f"(N0 {0.5 / (1 + m['lam']):.3f})   kF rf {r['kf']:.4f} M {m['kf']:.4f}")
fig.suptitle(f"Re Sigma(k,0) vicino a kF: frequenze reali contro Matsubara alla stessa d (lambda0 su |k-kF| < {LAM_DK:g} nei due codici)",
             x=0.01, ha="left")
fig.savefig(OUT, dpi=140)
print("scritto", OUT)
