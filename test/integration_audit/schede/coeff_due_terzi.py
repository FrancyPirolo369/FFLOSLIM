#!/usr/bin/env python3
"""Coefficiente di -Im Sigma(kF, w) ~ C |w|^(2/3) nelle due pipeline, a kF di ciascuna specie.
  Frequenze reali (cube): -ImS(kF, w) sui due lati, rapporto con |w|^(2/3) per decadi, fit a 2/3 fisso e libero.
  Asse immaginario, stesso stimatore per tutti: W(kF, iw) = -Im Sigma(kF, iw) / w^(2/3)
    - pipeline: trasformata spettrale delle righe ImS della cuba (static_gamma.sigma_iw_rows), interpolata a kF
    - Matsubara: stato M<P>w (colonna kF = sqrt(mu))
  Per una legge di potenza pura e simmetrica -ImS^R = C |w|^a vale W(iw) = C w^a / cos(pi a / 2), quindi a 2/3 C = W / 2.
  Riferimento MSCT (bolla senza Sigma): Eq. 52 di arXiv:2607.28335, gamma = 2^(-1/3) / sqrt3 (2P)^(4/3) / sqrt(1 - P^2) sull'asse
  immaginario, uguale per i due spin; Im Sigma reale = gamma / 2.
Uso (radice di SLIM): python3 test/integration_audit/schede/coeff_due_terzi.py"""
import glob, sys
import numpy as np
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
from static_gamma import sigma_iw_rows, load_cube

R = "out/report_20261103/mini_sct/"
CASI = {0.10: (["P0p10_d1e6x", "P0p10_L6tM", "P0p10_L6tT"], "M0.10w"), 0.50: (["P0p50_v30L"], "M0.50w")}
DEC = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])
FIN = ((1e-4, 1e-2), (1e-3, 1e-1))


def ultima(run):
    it = [int(d.split("iter")[1][:3]) for d in glob.glob(f"out/cluster/{run}/iter*/next_cubes") if glob.glob(f"{d}/A_komega_spindown*.npz")]
    return max(it) if it else None


def g_run(run, it):
    try:
        for l in open(f"out/cluster/{run}/loop.log", errors="ignore"):
            if f"iter {it} PAIR:" in l:
                sh = float(l.split("shift=")[1].split()[0].rstrip(","))
                return -4 * np.pi * sh - 0.5 * np.log(2)
    except OSError:
        pass
    return np.nan


def kf_vestito(cb, mu):
    k = cb["k"]
    re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(k.size)])
    e = k * k - mu + re0 - cb["sigma0"]
    i = np.flatnonzero(np.diff(np.sign(e)) != 0)
    j = i[np.argmin(np.abs(k[i] - np.sqrt(mu)))]
    return k[j] - e[j] * (k[j + 1] - k[j]) / (e[j + 1] - e[j])


def fit(w, y):
    m = (y > 0)
    lw, ly = np.log(w[m]), np.log(y[m])
    c23 = np.exp(np.mean(ly - 2 / 3 * lw))
    a, b = np.polyfit(lw, ly, 1)
    return c23, a, np.exp(b)


def riga(nome, x, y):
    return f"    {nome:26s}" + " ".join(f"{v:8.4f}" if np.isfinite(v) else "      --" for v in np.interp(np.log(DEC), np.log(x), y, left=np.nan, right=np.nan))


def pipeline(run, it, P, wt):
    out = {}
    for sp, mu in (("up", 1 + P), ("down", 1 - P)):
        cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{sp}*.npz")[0])
        kf = kf_vestito(cb, mu)
        j = int(np.clip(np.searchsorted(cb["k"], kf) - 1, 0, cb["k"].size - 2))
        t = (kf - cb["k"][j]) / (cb["k"][j + 1] - cb["k"][j])
        ims = lambda x: (1 - t) * np.interp(x, cb["w"][j], cb["ImS"][j]) + t * np.interp(x, cb["w"][j + 1], cb["ImS"][j + 1])
        wr = np.geomspace(1e-6, 3.0, 400)
        yp, ym = -ims(wr), -ims(-wr)
        s0 = -ims(np.array([0.0]))[0]
        S = sigma_iw_rows(cb["w"][j:j + 2], cb["ImS"][j:j + 2], wt)
        Wm = -((1 - t) * S[0] + t * S[1]).imag
        out[sp] = dict(kf=kf, kl=np.sqrt(mu), dk=cb["k"][j + 1] - cb["k"][j], wr=wr, yp=yp, ym=ym, s0=s0, Wm=Wm)
    return out


for P, (runs, mst) in CASI.items():
    z = np.load(f"{R}{mst}.npz")
    wt = z["wt"]
    print(f"\n================ P = {P:.2f} ================  Eq. 52 (MSCT): gamma {(2 * P) ** (4 / 3) / (np.sqrt(3) * 2 ** (1 / 3) * np.sqrt(1 - P * P)):.4f} "
          f"sull'asse immaginario, C reale = {(2 * P) ** (4 / 3) / (np.sqrt(3) * 2 ** (1 / 3) * np.sqrt(1 - P * P)) / 2:.4f}")
    nk = (z["ku"].size - 1) // 2
    mats = {"up": -z["du"][:, nk].imag, "down": -z["dd"][:, nk].imag}
    res = {}
    for run in runs:
        it = ultima(run)
        if it is None:
            continue
        res[(run, it)] = pipeline(run, it, P, wt)
    for sp in ("up", "down"):
        print(f"\n  spin {sp}            w = " + " ".join(f"{d:8.0e}" for d in DEC))
        print("   frequenze reali: -ImS(kF, w) / |w|^(2/3)")
        for (run, it), o in res.items():
            d = o[sp]
            print(f"   {run} it{it} (g {g_run(run, it):+.4f}); kF vestito {d['kf']:.5f} (sqrt mu {d['kl']:.5f}), passo righe {d['dk']:.1e}, "
                  f"-ImS(kF, 0) = {d['s0']:.2e}")
            print(riga("w > 0", d["wr"], d["yp"] / d["wr"] ** (2 / 3)))
            print(riga("w < 0", d["wr"], d["ym"] / d["wr"] ** (2 / 3)))
            al = lambda y: np.gradient(np.log(np.maximum(y, 1e-300)), np.log(d["wr"]))
            print(riga("esponente locale w > 0", d["wr"], al(d["yp"])))
            print(riga("esponente locale w < 0", d["wr"], al(d["ym"])))
            for lo, hi in FIN:
                m = (d["wr"] >= lo) & (d["wr"] <= hi)
                cp, ap, Ap = fit(d["wr"][m], d["yp"][m])
                cm, am, Am = fit(d["wr"][m], d["ym"][m])
                print(f"    fit [{lo:.0e}, {hi:.0e}]: a 2/3 fisso C+ {cp:.4f} C- {cm:.4f} | libero a+ {ap:.3f} (C {Ap:.4f})  a- {am:.3f} (C {Am:.4f})")
        print("   asse immaginario: W(kF, iw) / w^(2/3)   [a 2/3 puro: C reale = meta']")
        for (run, it), o in res.items():
            print(riga(f"pipeline {run[5:]} it{it}", wt, o[sp]["Wm"] / wt ** (2 / 3)))
        print(riga(f"Matsubara {mst}", wt, mats[sp] / wt ** (2 / 3)))
        al = np.gradient(np.log(np.maximum(mats[sp], 1e-300)), np.log(wt))
        print(riga(f"  esponente locale {mst}", wt, al))
        for (run, it), o in res.items():
            print(riga(f"  esponente locale {run[5:]}", wt, np.gradient(np.log(np.maximum(o[sp]['Wm'], 1e-300)), np.log(wt))))
        for lo, hi in FIN:
            m = (wt >= lo) & (wt <= hi)
            c, a, A = fit(wt[m], mats[sp][m])
            s = f"    fit [{lo:.0e}, {hi:.0e}] Matsubara: a 2/3 fisso {c:.4f} (C reale {c / 2:.4f}) | libero a {a:.3f}"
            for (run, it), o in res.items():
                cp, ap, _ = fit(wt[m], o[sp]["Wm"][m])
                s += f" || {run[5:]}: {cp:.4f} (C reale {cp / 2:.4f}), a {ap:.3f}"
            print(s)
    print(f"  griglia wt Matsubara: {wt[0]:.1e} .. {wt[-1]:.0f}, {wt.size} nodi")
