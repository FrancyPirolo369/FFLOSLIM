#!/usr/bin/env python3
"""Il ciclo e' corretto?  Per ogni run, sull'ultima iterazione completa (4 nov 2026):
  - righe sopracritiche: quante hanno ReGamma_s^-1(Q, 0) > 0 (devono essere 0: li' Gamma non e' analitica);
  - difetto analitico: Gamma(iO) diretta contro la dispersiva della sua ImGamma, righe 0.9-1.4 Q_FF a O = 1e-3 (sano: pochi % vicino al pin per i nodi in Omega, < 1% lontano);
  - convergenza: |ImSigma| grezza / cuba alla riga kF, a piu' w (punto fisso = 1): grezza = (uscita - (1 - a) ingresso) / a.
Uso: python3 loop_check.py [BASE GLOB]   (default ../out, P0p[0-4]*_L6t[MKFDT])"""
import glob
import json
import os
import re
import sys

import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else "../out"
PAT = sys.argv[2] if len(sys.argv) > 2 else "P0p[0-4]*_L6t[MKFDT]"
W = [1e-5, 1e-4, 1e-3, 1e-2]
DELTA_RIGA = 2e-6


def hil(x, f, z):
    """(1/pi) int dx f(x) / (x - z), f lineare a tratti: forma chiusa (i trapezi sbagliano del 5-10% a piccole O)"""
    dx = np.diff(x)
    m = np.diff(f) / dx
    q0 = f[:-1] - m * x[:-1]
    return np.sum(m * dx + (q0 + m * z) * np.log((x[1:] - z) / (x[:-1] - z))) / np.pi


def difetto(w, ri, ii, O=1e-3, ref=1.0):
    g = 1 / (ri + 1j * ii)
    i0 = int(np.argmin(np.abs(w)))
    c = ri[i0] - hil(w, ii, 1j * 1e-9).real
    a = lambda o: 1 / (c + hil(w, ii, 1j * o))
    d = a(O) - a(ref)
    b = hil(w, g.imag, 1j * O) - hil(w, g.imag, 1j * ref)
    return abs(d - b) / max(abs(d), 1e-30)


for d in sorted(glob.glob(os.path.join(BASE, PAT))):
    m = re.search(r"P0p(\d+)_", d)
    P = float("0." + m.group(1))
    qff = (1 + P) ** 0.5 - (1 - P) ** 0.5
    ok = None
    for itd in sorted(glob.glob(d + "/iter*"), reverse=True):
        if os.path.exists(itd + "/pairbuild/pair/pair_gamma_table.npz") and os.path.exists(itd + "/density/density_summary.txt") and glob.glob(itd + "/next_cubes/A_komega_spinup_*.npz"):
            ok = itd
            break
    if ok is None:
        print(f"{os.path.basename(d):14s} nessuna iterazione completa")
        continue
    it = int(ok[-3:])
    txt = open(ok + "/density/density_summary.txt", errors="ignore").read()
    # lo spostamento vero e' raw + delta: senza delta la riga del pin ha Gamma^-1(0) = 0 e il test non ha senso
    s = float(re.search(r"pair_raw_thouless_shift\s+(\S+)", txt).group(1)) + float(re.search(r"subcritical_delta\s+(\S+)", txt).group(1))
    qs = float(re.search(r"pair_q_selected\s+(\S+)", txt).group(1))
    z = np.load(ok + "/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
    q, w, re_, im = np.asarray(z["q"]), np.asarray(z["omega"]), np.asarray(z["ReInvGamma"]), np.asarray(z["ImInvGamma"])
    r0 = re_[:, int(np.argmin(np.abs(w)))] - s
    x = q / qff
    sup = np.flatnonzero((r0 > DELTA_RIGA) & (x < 2))
    testo = f"{os.path.basename(d):14s} it{it:<3d} pin {qs / qff:.4f} Q_FF | righe sopracritiche {sup.size}" + (f" ({x[sup[0]]:.3f}-{x[sup[-1]]:.3f})" if sup.size else "")
    righe = np.flatnonzero((x > 0.9) & (x < 1.4))
    dif = [difetto(w, re_[j] - s, im[j]) for j in righe]
    jp = int(np.argmin(np.abs(q - qs)))
    lontane = [v for j, v in zip(righe, dif) if abs(x[j] - x[jp]) > 0.02]
    print(testo + f" | difetto analitico max {100 * np.max(dif):.1f}% a {x[righe[int(np.argmax(dif))]]:.3f}, al pin {100 * dif[int(np.argmin(np.abs(righe - jp)))]:.1f}%, lontano dal pin {100 * max(lontane):.1f}%")
    a = 0.4
    if os.path.exists(d + "/config.json"):
        a = float(json.load(open(d + "/config.json")).get("alpha", 0.4))
    prev = sorted(glob.glob(f"{d}/iter{it - 1:03d}/next_cubes/A_komega_spin*.npz"))
    if not prev:
        print("      iterazione precedente assente: convergenza non calcolabile")
        continue
    for sp, mk in (("up", "mu_up"), ("down", "mu_dn")):
        c1 = np.load(glob.glob(f"{ok}/next_cubes/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
        c0 = np.load(glob.glob(f"{d}/iter{it - 1:03d}/next_cubes/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
        kf = float(c1[mk]) ** 0.5
        i1, i0 = int(np.argmin(np.abs(np.asarray(c1["k"]) - kf))), int(np.argmin(np.abs(np.asarray(c0["k"]) - kf)))
        av = lambda c, i, o: 0.5 * (abs(np.interp(o, c["w"][i], c["ImS"][i])) + abs(np.interp(-o, c["w"][i], c["ImS"][i])))
        rr = [((av(c1, i1, o) - (1 - a) * av(c0, i0, o)) / a) / av(c1, i1, o) for o in W]
        print(f"      {sp:4s} grezza/cuba a w = " + " ".join(f"{o:.0e}: {v:5.2f}" for o, v in zip(W, rr)))
