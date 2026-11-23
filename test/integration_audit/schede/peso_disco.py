#!/usr/bin/env python3
"""Quanto e' critico il disco Q < Q_FF: Matsubara contro tabella della pipeline, dalla riga Gamma^-1(Q, 0) gia' salvata.
Delta(Q) = massimo del disco - ReGamma^-1(Q, 0), in 1e-5.  Peso = int Q dQ / (delta + Delta), con Q in unita' Q_FF: e' la parte statica
di int d^2Q Gamma(Q, 0), quindi solo un indicatore di quanto il disco pesa in Sigma, non Sigma.
Rumore = scarto rms di ogni riga dalla mediana mobile su 5 righe, sul tratto Q < 0.5 Q_FF.
Uso (radice di SLIM): python3 test/integration_audit/schede/peso_disco.py"""
import glob
import os

import numpy as np

R = "out/report_20261103/mini_sct/"
DELTA = (0.1, 1.0, 3.0, 10.0)      # in 1e-5


def disco(x, y):
    o = np.argsort(x)
    x, y = np.asarray(x)[o], np.asarray(y)[o]
    k = (x > 0.002) & (x < 1.0)
    u, i = np.unique(x[k], return_index=True)
    return u, y[k][i]


def peso(x, y, d):
    return float(np.trapezoid(x / (d + y.max() - y), x))


def rumore(x, y):
    k = np.flatnonzero(x < 0.5)
    if k.size < 7:
        return float("nan")
    m = np.array([np.median(y[max(i - 2, 0):i + 3]) for i in k])
    return float(np.sqrt(np.mean((y[k] - m) ** 2)))


def tabella(run, it=None):
    fs = sorted(glob.glob(f"out/cluster/{run}/iter*/pairbuild/pair/pair_gamma_table.npz"))
    if it is not None:
        fs = [f for f in fs if f"iter{it:03d}" in f]
    if not fs:
        return None
    z = np.load(fs[-1], allow_pickle=True)
    q, w = np.asarray(z["q"]), np.asarray(z["omega"])
    r = np.asarray(z["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
    P = float(run[3:5]) / 100
    return disco(q / (np.sqrt(1 + P) - np.sqrt(1 - P)), 1e5 * r)


def stato(tag):
    f = R + tag + ".npz"
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return disco(z["xs"], z["p0"])


print("delta in 1e-5.  vicine = righe del disco entro 0.5e-5 dal massimo")
print(f"{'':28s}{'righe':>6s}{'vicine':>8s}{'rumore':>8s}{'Delta(Q<.4)':>13s}   peso a delta = " + " ".join(f"{d:6g}" for d in DELTA))
for nome, c in (("Matsubara .65", stato("M0.65")), ("pipeline  .65 v30L", tabella("P0p65_v30L")),
                ("Matsubara .70", stato("M0.70")), ("pipeline  .70 v30L", tabella("P0p70_v30L")),
                ("Matsubara .75", stato("M0.75")), ("pipeline  .75 v30L it8", tabella("P0p75_v30L", 8)),
                ("Matsubara .80", stato("M0.80")), ("pipeline  .80 v30L it8", tabella("P0p80_v30L", 8))):
    if c is None:
        print(f"{nome:28s} manca")
        continue
    u, v = c
    D = v.max() - v
    print(f"{nome:28s}{u.size:6d}{int((D < 0.5).sum()):8d}{rumore(u, v):8.2f}{np.median(D[u < 0.4]):13.2f}                  " + " ".join(f"{peso(u, v, d):6.2f}" for d in DELTA))
