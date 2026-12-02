#!/usr/bin/env python3
"""Perche' la cupola: Pi(Q, 0) di fermioni liberi con smorzamento assegnato (4 nov 2026).  Stessa formula di modello_cupola.py,
con nodi fino a w = 1e-13 (a Q_FF esatto l'integrando ~ w^(-1/2) lascia un resto ~ sqrt(w_min)).
Attesa analitica vicino a Q_FF, per dQ = Q - Q_FF > 0, con G = 1 / (i(w + c w^a) - xi):
  Pi_sing ~ int dw Re[1 / sqrt(dQ + i c w^a)] - (dQ = 0) ~ F(a) dQ^(1/a - 1/2),  F(1) = 0,  F(a < 1) > 0
quindi con a = 1 (solo Z) il massimo resta a Q_FF; con 2/3 <= a < 1 Pi sale subito a destra di Q_FF per qualunque c;
con a < 2/3 sale solo se c e' abbastanza piccolo.
Modi (radice di SLIM):
  potenze P1:P2 a1:a2 c1:c2        Gamma = c w^a su entrambi gli spin
  righe RUN:IT [RUN:IT ...]        Gamma e parte reale R(w) dalla riga kF delle cube, con e senza R"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from modello_cupola import radiale

NTH = int(os.environ.get("NTH", "800"))
NOM = int(os.environ.get("NOM", "1400"))
WORKERS = int(os.environ.get("WORKERS", "10"))
OM = np.geomspace(1e-13, 2000.0, NOM)
XS_FINE = np.array([0.98, 0.995, 0.999, 1.0, 1.0001, 1.0003, 1.001, 1.003, 1.01, 1.02, 1.03, 1.05, 1.1])
XS_RIGHE = np.array([0.95, 0.98, 1.0, 1.005, 1.01, 1.02, 1.03, 1.04, 1.05, 1.07, 1.1, 1.15])


def pi_q(arg):
    """arg: Q, Gamma_up(w), Gamma_dn(w), R_up(w), R_dn(w), mu_up, mu_dn"""
    Q, gu, gd, ru, rd, mu, md = arg
    qff = np.sqrt(mu) - np.sqrt(md)
    th = np.concatenate((np.geomspace(1e-8, np.pi, NTH), np.linspace(0, np.pi, NTH)))
    if abs(Q - qff) > 1e-12:
        h = np.arccos(np.clip((mu + Q * Q - md) / (2 * np.sqrt(mu) * Q), -1, 1))
        g = np.geomspace(1e-9, 0.5, NTH // 3)
        th = np.concatenate((th, np.abs(h - g), h + g, [h]))
    th = np.unique(th[(th >= 0) & (th <= np.pi)])
    a, b = (OM + gu)[:, None], (OM + gd)[:, None]
    mw, dw = (mu - ru)[:, None], (md - rd)[:, None]
    out = np.empty((OM.size, th.size))
    for i in range(0, th.size, 200):
        t = th[i:i + 200]
        out[:, i:i + 200] = radiale(a, b, Q, np.cos(t)[None, :], mw, dw).real
    return float(np.trapezoid(np.trapezoid(out, th, axis=1), OM)) / (2 * np.pi ** 3)


def riga(pool, xs, gu, gd, ru, rd, mu, md, rif):
    qff = np.sqrt(mu) - np.sqrt(md)
    p = np.array(list(pool.map(pi_q, [(x * qff, gu, gd, ru, rd, mu, md) for x in xs])))
    r = 1e5 * (p - p[rif])
    return r, xs[int(np.argmax(r))], float(np.max(r))


def potenze(pool, ps, alfas, cs):
    zero = np.zeros_like(OM)
    for P in ps:
        mu, md = 1 + P, 1 - P
        print(f"P = {P}  Q_FF {np.sqrt(mu) - np.sqrt(md):.5f}   Pi(Q) - Pi(Q_FF) [1e-5]")
        print("alfa     c    " + " ".join(f"{x:8.4f}" for x in XS_FINE) + "   max a Q/QFF, altezza")
        for al in alfas:
            for c in cs:
                g = c * OM ** al
                r, xm, h = riga(pool, XS_FINE, g, g, zero, zero, mu, md, 3)
                print(f"{al:5.3f} {c:6.3g} " + " ".join(f"{v:8.2f}" for v in r) + f"   {xm:.4f} {h:.2f}", flush=True)


def dalla_riga(c, kf):
    i = int(np.argmin(np.abs(np.asarray(c["k"]) - kf)))
    wr, im = np.asarray(c["w"][i]), np.abs(np.asarray(c["ImS"][i]))
    k = np.isfinite(wr) & np.isfinite(im)
    o, idx = np.unique(wr[k], return_index=True)
    im = im[k][idx]
    x = np.unique(np.abs(o[o != 0]))                # R(w) dalla parte antisimmetrica, cosi' l'integrando resta regolare a x = 0
    ra = (np.interp(x, o, im) - np.interp(-x, o, im)) / np.pi
    g = np.array([(w / np.pi) * np.trapezoid(im / (o * o + w * w), o) for w in OM])
    r = np.array([w * w * np.trapezoid(ra / (x * (x * x + w * w)), x) for w in OM])
    return g, r


def righe(pool, coppie):
    for s in coppie:
        run, it = s.split(":")
        up = np.load(glob.glob(f"{run}/iter{int(it):03d}/next_cubes/A_komega_spinup_*.npz")[0], allow_pickle=True)
        dn = np.load(glob.glob(f"{run}/iter{int(it):03d}/next_cubes/A_komega_spindown_*.npz")[0], allow_pickle=True)
        mu, md = float(up["mu_up"]), float(up["mu_dn"])
        gu, ru = dalla_riga(up, np.sqrt(mu))
        gd, rd = dalla_riga(dn, np.sqrt(md))
        zero = np.zeros_like(OM)
        w = [1e-3, 1e-2, 3e-2]
        print(f"{run} it{it}: Gamma_up {np.round(np.interp(w, OM, gu), 4)} dn {np.round(np.interp(w, OM, gd), 4)}"
              f"  R_up {np.round(np.interp(w, OM, ru), 4)} dn {np.round(np.interp(w, OM, rd), 4)}")
        print("             " + " ".join(f"{x:7.3f}" for x in XS_RIGHE) + "   max a Q/QFF, altezza")
        for nome, a, b in (("senza R", zero, zero), ("con R", ru, rd)):
            r, xm, h = riga(pool, XS_RIGHE, gu, gd, a, b, mu, md, 2)
            print(f"{nome:12s} " + " ".join(f"{v:7.1f}" for v in r) + f"   {xm:.3f} {h:.1f}", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as pool:
        if sys.argv[1] == "potenze":
            fl = lambda s: [float(eval(v)) for v in s.split(":")]
            potenze(pool, fl(sys.argv[2]), fl(sys.argv[3]), fl(sys.argv[4]))
        else:
            righe(pool, sys.argv[2:])
