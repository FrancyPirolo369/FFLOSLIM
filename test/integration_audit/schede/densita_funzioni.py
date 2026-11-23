"""Da dove viene l'eccesso di densita' a P bassa (3 nov 2026): stato d1e6x (seme vestito) contro l'ultimo stato della
ricetta finale, per spin.  Colonne:
  1. Delta n(<k): densita' in piu' accumulata fino a k, in % della densita' libera (dove nasce l'eccesso);
  2. ReSigma(k, 0) - sigma0: la dispersione statica relativa al livello di Fermi (zero a kF per costruzione);
  3. |ImSigma(kF, w)|: lo smorzamento vicino al livello di Fermi (log-log);
  4. A(k, w < 0) a k = 1.5 kF e 2.5 kF: il peso occupato sopra kF (coda incoerente sotto il livello di Fermi).
Lanciare con: python3 test/integration_audit/schede/densita_funzioni.py [P0p40_L6tT 5]"""
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

import comune  # noqa: F401  (porta nella radice di SLIM)

RUN = sys.argv[1] if len(sys.argv) > 1 else "P0p40_L6tT"
IT = int(sys.argv[2]) if len(sys.argv) > 2 else 5
STATI = {"d1e6x it8 (seme)": f"out/seeds_lowP/{RUN.split('_')[0]}_L6t/iter000/next_cubes",
         f"ricetta finale it{IT}": f"out/cluster/{RUN}/iter{IT:03d}/next_cubes"}
COL = {0: "#0072B2", 1: "#D55E00"}
OUT = f"out/report_20261103/densita_funzioni_{RUN}_it{IT}.png"


def carica(cd, sp):
    c = np.load(glob.glob(f"{cd}/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
    mu = float(c["mu_up"] if sp == "up" else c["mu_dn"])
    return dict(k=np.asarray(c["k"]), w=np.asarray(c["w"]), A=np.asarray(c["A"]), ReS=np.asarray(c["ReS"]),
                ImS=np.asarray(c["ImS"]), s0=float(c["sigma0"]), mu=mu, kf=np.sqrt(mu))


fig, axs = plt.subplots(2, 4, figsize=(19, 8.5), layout="constrained")
for r, (sp, nome) in enumerate((("down", "minoritario"), ("up", "maggioritario"))):
    st = {lab: carica(cd, sp) for lab, cd in STATI.items()}
    base = st[next(iter(st))]
    kk = base["k"]
    occ = {lab: np.array([np.trapezoid(np.where(s["w"][i] <= 0, s["A"][i], 0.0), s["w"][i]) for i in range(s["k"].size)])
           for lab, s in st.items()}
    tgt = base["mu"] / 2.0
    for n, (lab, s) in enumerate(st.items()):
        o = np.interp(kk, s["k"], occ[lab])
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (kk[1:] * o[1:] + kk[:-1] * o[:-1]) * np.diff(kk))])
        cum0 = np.concatenate([[0.0], np.cumsum(0.5 * (kk[1:] * np.where(kk[1:] <= base["kf"], 1, 0)
                                                     + kk[:-1] * np.where(kk[:-1] <= base["kf"], 1, 0)) * np.diff(kk))])
        axs[r, 0].plot(kk / base["kf"], 100 * (cum - cum0) / tgt, color=COL[n], lw=1.6, label=lab)
        i0 = [int(np.argmin(np.abs(s["w"][i]))) for i in range(s["k"].size)]
        re0 = np.array([np.interp(0.0, s["w"][i], s["ReS"][i]) for i in range(s["k"].size)]) - s["s0"]
        axs[r, 1].plot(s["k"] / s["kf"], re0, color=COL[n], lw=1.6, label=lab)
        j = int(np.argmin(np.abs(s["k"] - s["kf"])))
        wp = np.geomspace(1e-5, 30, 200)
        im = 0.5 * (np.abs(np.interp(wp, s["w"][j], s["ImS"][j])) + np.abs(np.interp(-wp, s["w"][j], s["ImS"][j])))
        axs[r, 2].loglog(wp, im, color=COL[n], lw=1.6, label=lab)
        for f, ls in ((1.5, "-"), (2.5, "--")):
            i = int(np.argmin(np.abs(s["k"] - f * s["kf"])))
            m = s["w"][i] < 0
            axs[r, 3].semilogy(s["w"][i][m], np.maximum(s["A"][i][m], 1e-8), ls, color=COL[n], lw=1.3,
                               label=f"{lab}, k = {f:g} kF")
    axs[r, 0].axhline(0, color="0.6", lw=0.8)
    axs[r, 0].set(xlabel=r"$k / k_F$", ylabel=r"$n(<k) - n_{libera}(<k)$  [% di $n$]", xlim=(0, 8 / base["kf"]),
                  title=f"{nome}: densita' accumulata fino a k")
    axs[r, 1].axhline(0, color="0.6", lw=0.8)
    axs[r, 1].set(xlabel=r"$k / k_F$", ylabel=r"Re$\Sigma(k, 0) - \sigma_0$", xlim=(0, 4), title=f"{nome}: dispersione statica")
    axs[r, 2].set(xlabel=r"$|\omega|$", ylabel=r"$|$Im$\Sigma(k_F, \omega)|$ (media $\pm\omega$)", title=f"{nome}: smorzamento a kF")
    axs[r, 3].set(xlabel=r"$\omega$", ylabel=r"$A(k, \omega < 0)$", xlim=(-30, 0), ylim=(1e-5, 1),
                  title=f"{nome}: peso occupato sopra kF")
    for a in axs[r]:
        a.grid(alpha=0.3)
        a.legend(frameon=False, fontsize=8)
fig.suptitle(f"{RUN}: da dove viene l'eccesso di densita' (d1e6x contro ricetta finale)")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=105)
print(OUT)
