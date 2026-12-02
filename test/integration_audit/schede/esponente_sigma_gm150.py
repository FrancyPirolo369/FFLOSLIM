#!/usr/bin/env python3
"""Esponente di -Im Sigma(kF, w) a g = -1.5 (29 nov): stati normali gm150 alla d* (frequenze reali e candidato Matsubara alla stessa d)
e stati critici a P = 0.20 (rf P0p20_L6tM; Matsubara M0.20poliKL delta 1e-6, M0.20poliIR1em9 delta 1e-9).
  rf asse reale: -ImS(kF vestito, +-w) dalla cuba, kF vestito = zero di k^2 - mu + ReS(k, 0) - sigma0 (come coeff_due_terzi.py),
                 floor -ImS(kF, 0) tolto prima della derivata logaritmica.
  asse immaginario: -Im D(kF, iw), D = Sigma(k, iw) - Sigma(kF, 0); rf = confronto_pipeline.StatoP, Matsubara = StatoM.
  Per -ImS^R = C|w|^a (a < 1, simmetrica) l'asse immaginario ha lo stesso esponente: W(iw) = C w^a / cos(pi a / 2).
Esponente locale a(w) = d ln(-ImS) / d ln w per decadi e fit liberi su finestre.  Figura out/integration_audit/esponente_sigma_gm150.png.
Uso (da X_FFLO_SLIM):  FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/esponente_sigma_gm150.py"""
import glob
import json
import os
import re
import sys

sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
import confronto_pipeline as cp                                     # noqa: E402
import matplotlib                                                   # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

R = "out/report_20261103/mini_sct/"
DEC = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
FIN = ((1e-4, 1e-2), (1e-3, 1e-1), (1e-2, 0.3))
WR = np.geomspace(1e-6, 3.0, 500)
WI = np.geomspace(1e-6, 3.0, 300)


def kf_vestito(cb, mu):
    k = cb["k"]
    re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(k.size)])
    e = k * k - mu + re0 - cb["sigma0"]
    i = np.flatnonzero(np.diff(np.sign(e)) != 0)
    j = i[np.argmin(np.abs(k[i] - np.sqrt(mu)))]
    return k[j] - e[j] * (k[j + 1] - k[j]) / (e[j + 1] - e[j])


def loc(w, y):
    return np.gradient(np.log(np.maximum(y, 1e-300)), np.log(w))


def fit(w, y, lo, hi):
    m = (w >= lo) & (w <= hi) & (y > 0)
    return np.polyfit(np.log(w[m]), np.log(y[m]), 1)[0]


def decadi(w, a):
    return " ".join(f"{v:6.3f}" if np.isfinite(v) else "    --" for v in np.interp(np.log(DEC), np.log(w), a, left=np.nan, right=np.nan))


def rf(run, P):
    nc = sorted(glob.glob(f"out/cluster/{run}/iter*/next_cubes"))[-1]
    o = {}
    for spec, cbn, mu in (("up", "up", 1 + P), ("dn", "down", 1 - P)):
        cb = cp.load_cube(glob.glob(f"{nc}/A_komega_spin{cbn}_iter*.npz")[0])
        kf = kf_vestito(cb, mu)
        j = int(np.clip(np.searchsorted(cb["k"], kf) - 1, 0, cb["k"].size - 2))
        t = (kf - cb["k"][j]) / (cb["k"][j + 1] - cb["k"][j])
        ims = lambda x: (1 - t) * np.interp(x, cb["w"][j], cb["ImS"][j]) + t * np.interp(x, cb["w"][j + 1], cb["ImS"][j + 1])
        s0 = -ims(np.array([0.0]))[0]
        yp, ym = -ims(WR) - s0, -ims(-WR) - s0
        yi = -cp.StatoP(cb, np.sqrt(mu)).D(WI, [np.sqrt(mu)])[:, 0].imag
        o[spec] = dict(kf=kf, s0=s0, yp=yp, ym=ym, yi=yi, it=nc.split("iter")[1][:3])
    return o


def mats(nome, P):
    z = np.load(R + nome + ".npz")
    return {spec: dict(yi=-cp.StatoM(z, spec, np.sqrt(1 + (P if spec == "up" else -P))).D(WI, [np.sqrt(1 + (P if spec == "up" else -P))])[:, 0].imag)
            for spec in ("up", "dn")}


casi = []
for d in sorted(glob.glob("out/cluster/P0p*_gm150")):
    t = os.path.basename(d)
    P = float("0." + t.split("_")[0][3:])
    c = re.search(r"candidato (\S+)", open(f"{R}radice_P{P:.2f}_gm150.esito").read()).group(1)
    casi.append((P, json.load(open(d + "/config.json"))["delta"], t, c))
crit = (0.20, 0.0, "P0p20_L6tM", None)

res = {}
for P, dd, run, c in [crit] + casi:
    res[run] = dict(P=P, d=dd, rf=rf(run, P), M=mats(c, P) if c else None, c=c)
Mc = {"M0.20poliKL (crit, delta 1e-6)": mats("M0.20poliKL", 0.20), "M0.20poliIR1em9 (crit, delta 1e-9)": mats("M0.20poliIR1em9", 0.20)}

print("esponente locale d ln(-ImS) / d ln w alle decadi w = " + " ".join(f"{x:6.0e}" for x in DEC))
for spec in ("up", "dn"):
    print(f"\n===================== {'maggioritario' if spec == 'up' else 'minoritario'} ({spec}) =====================")
    for run, r in res.items():
        o = r["rf"][spec]
        print(f"\n P {r['P']:.2f}  d {r['d']:.2e}  {run} it{o['it']}  kF vest {o['kf']:.5f}  floor -ImS(kF,0) {o['s0']:.1e}"
              + (f"   Matsubara {r['c']}" if r["c"] else "   (stato critico)"))
        print("   rf reale  w>0   " + decadi(WR, loc(WR, o["yp"])))
        print("   rf reale  w<0   " + decadi(WR, loc(WR, o["ym"])))
        print("   rf  iw          " + decadi(WI, loc(WI, o["yi"])))
        if r["M"]:
            print("   Mats iw         " + decadi(WI, loc(WI, r["M"][spec]["yi"])))
        s = "   fit liberi:"
        for lo, hi in FIN:
            s += f"  [{lo:.0e},{hi:.0e}] rf+ {fit(WR, o['yp'], lo, hi):.3f} rf- {fit(WR, o['ym'], lo, hi):.3f} rf_iw {fit(WI, o['yi'], lo, hi):.3f}"
            if r["M"]:
                s += f" M_iw {fit(WI, r['M'][spec]['yi'], lo, hi):.3f}"
            s += " |"
        print(s)
    for nome, m in Mc.items():
        print(f"\n {nome}")
        print("   Mats iw         " + decadi(WI, loc(WI, m[spec]["yi"])))
        print("   fit liberi:" + "".join(f"  [{lo:.0e},{hi:.0e}] {fit(WI, m[spec]['yi'], lo, hi):.3f} |" for lo, hi in FIN))

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
fig, ax = plt.subplots(2, 2, figsize=(13, 8.4), layout="constrained", sharex=True)
cm = matplotlib.colormaps["viridis"]
for j, spec in enumerate(("up", "dn")):
    for i, (lab, key) in enumerate((("frequenze reali, asse reale (w > 0, floor tolto)", "yp"), ("asse immaginario: rf (pieno), Matsubara (tratteggio)", "yi"))):
        a = ax[i, j]
        for n, (run, r) in enumerate(res.items()):
            col = "k" if r["c"] is None else cm(0.85 * (n - 1) / max(len(casi) - 1, 1))
            lw = 2.2 if r["c"] is None else 1.4
            w = WR if key == "yp" else WI
            lb = f"P {r['P']:.2f}" + (" critico (L6tM)" if r["c"] is None else f", d {r['d']:.1e}")
            a.semilogx(w, loc(w, r["rf"][spec][key]), "-", color=col, lw=lw, label=lb)
            if key == "yi" and r["M"]:
                a.semilogx(WI, loc(WI, r["M"][spec]["yi"]), "--", color=col, lw=1.1)
        if key == "yi":
            for (nome, m), ls in zip(Mc.items(), (":", "-.")):
                a.semilogx(WI, loc(WI, m[spec]["yi"]), ls, color="#D55E00", lw=1.6, label=nome)
        for v in (2 / 3, 0.5, 1.0, 2.0):
            a.axhline(v, color="#999999", lw=0.7, ls=":")
        a.set_ylim(0, 2.3)
        a.set_ylabel("d ln(−Im Σ) / d ln ω")
        a.set_title(f"({'abcd'[2 * i + j]}) {'maggioritario' if spec == 'up' else 'minoritario'} a kF — {lab}", loc="left", fontsize=9.5)
        if i == 1:
            a.set_xlabel("ω")
        a.legend(frameon=False, fontsize=7.5, ncol=2)
fig.suptitle("g = −1.5: esponente locale di −Im Σ(kF, ω)", fontsize=11)
fig.savefig("out/integration_audit/esponente_sigma_gm150.png", dpi=150)
print("\nscritto out/integration_audit/esponente_sigma_gm150.png")
