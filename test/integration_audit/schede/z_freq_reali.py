#!/usr/bin/env python3
"""Z_sigma(kF) negli stati in frequenze reali della famiglia a coupling fisso (run dfixg / dfixpk a d = d* di Matsubara, 0.40 = L6tM
critica), contro Matsubara (verifiche radice v3).  Due stime dalle cube:
  Z_reale = 1 / (1 - dReSigma/dw |_0)  (retta su |w| <= WF sulle righe a kF vestito)
  Z(iw)   = 1 / (1 + W(iw)/w)  sull'asse immaginario, W = -Im[c0 + i c1 w + int rho/(iw - e)] (c1 = raccordo ReS - KK[ImS], come
            densita_linea.stato_cubi): stessa definizione di Matsubara.
Uso (da X_FFLO_SLIM): FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/z_freq_reali.py"""
import glob, re, sys
import numpy as np
sys.argv = ["x"]
sys.path[:0] = ["test"]
from static_gamma import load_cube, sigma_iw_rows, sigma_const

RUNS = [(0.40, "P0p40_L6tM", 17), (0.45, "P0p45_dfixg", 24), (0.50, "P0p50_dfixg", 18), (0.60, "P0p60_dfixg", 19), (0.60, "P0p60_dfixpk", 13),
        (0.70, "P0p70_dfixg", 22), (0.70, "P0p70_dfixpk", 9), (0.75, "P0p75_dfixg", 19), (0.90, "P0p90_dfixg", 15)]
R = "out/report_20261103/mini_sct/"
WI = np.array([1e-6, 1e-5, 1e-4, 1e-3])


def zmats(P):
    f = glob.glob(f"{R}radice_P{P:.2f}.esito") + glob.glob(f"{R}radice_P{P:g}.esito")
    if not f:
        return None
    ver = re.search(r"verifica (M\S+)", open(f[0]).read()).group(1)
    l = [x for x in open(R + ver + ".log") if "distanza" in x][-1]
    u = [float(v) for v in re.search(r"up ([\d.e-]+)/([\d.e-]+)/([\d.e-]+) m\*", l).groups()]
    d = [float(v) for v in re.search(r"dn ([\d.e-]+)/([\d.e-]+)/([\d.e-]+) m\*", l).groups()]
    return dict(up=u, dn=d, d=float(re.search(r"distanza ([\d.e+-]+)", l).group(1)))


def z_cuba(run, it, sp, mu):
    cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{sp}*.npz")[0])
    k = cb["k"]
    re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(k.size)])
    e = k * k - mu + re0 - cb["sigma0"]
    i = np.flatnonzero(np.diff(np.sign(e)) != 0)
    j = i[np.argmin(np.abs(k[i] - np.sqrt(mu)))]
    kf = k[j] - e[j] * (k[j + 1] - k[j]) / (e[j + 1] - e[j])
    t = (kf - k[j]) / (k[j + 1] - k[j])
    rows = slice(j, j + 2)
    w, ReS, ImS = cb["w"][rows], cb["ReS"][rows], cb["ImS"][rows]
    out = {}
    for wf in (1e-4, 1e-3):
        sl = []
        for r in range(2):
            m = np.abs(w[r]) <= wf
            sl.append(np.polyfit(w[r][m], ReS[r][m], 1)[0] if m.sum() >= 3 else np.nan)
        out[f"Zre{wf:.0e}"] = 1.0 / (1.0 - ((1 - t) * sl[0] + t * sl[1]))
    c0, c1, _ = sigma_const(w, ReS, ImS)
    S = sigma_iw_rows(w, ImS, WI) + 1j * c1[:, None] * WI[None, :]
    W = -((1 - t) * S[0] + t * S[1]).imag
    out["Ziw"] = 1.0 / (1.0 + W / WI)
    out["c1"] = (1 - t) * c1[0] + t * c1[1]
    out["nw_basso"] = int(np.sum(np.abs(w[0]) < 1e-4))
    return out


print("Z(kF) in frequenze reali (cube) contro Matsubara (radice v3).  Z(iw) a w = " + " ".join(f"{x:.0e}" for x in WI))
for P, run, it in RUNS:
    zm = zmats(P)
    for sp, mu, key in (("up", 1 + P, "up"), ("down", 1 - P, "dn")):
        o = z_cuba(run, it, sp, mu)
        mm = f"Mats Z(1e-6,1e-4) {zm[key][0]:.4f} {zm[key][1]:.4f}" if zm else "Mats: critico (pavimento delta)"
        print(f"{P:.2f} {run[6:]:7s} it{it:2d} {key}: Z_reale(|w|<=1e-4) {o['Zre1e-04']:.4f}  (<=1e-3) {o['Zre1e-03']:.4f}  | Z(iw) "
              + " ".join(f"{z:.4f}" for z in o["Ziw"]) + f"  | c1 {o['c1']:+.2e}, nodi |w|<1e-4 {o['nw_basso']}  || {mm}")
