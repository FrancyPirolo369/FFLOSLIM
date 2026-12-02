#!/usr/bin/env python3
"""Prova a costo basso dell'errore della griglia omega di Sigma alla buca di soglia (28 ott).  Forza bruta 0.98 it8 a
kF_dn: alla buca (w ~ 100) il motore da' |ImSigma| +12.8% (nodi di Sigma distanti 11).  Qui, per ogni riga k <= 8 del
minoritario, ImSigma viene moltiplicata per FATTORE entro +-HALF attorno al minimo di |ImSigma| sul lato w in (50, 300);
ReSigma += KK della differenza, sigma0 invariato, A rifatta con Dyson.  L'altro spin copiato.  Poi Thouless esatta.
Uso (radice di SLIM): python3 test/integration_audit/dip_proxy_cube.py CARTELLA_CUBE CARTELLA_USCITA [FATTORE=0.887] [HALF=15]"""
import glob
import os
import shutil
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.pair_gamma import kk_pv_linear_at

cdir, out = sys.argv[1], sys.argv[2]
F = float(sys.argv[3]) if len(sys.argv) > 3 else 0.887
HALF = float(sys.argv[4]) if len(sys.argv) > 4 else 15.0
os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(cdir, "A_komega_spin*_iter*.npz"))):
    if "spindown_" not in os.path.basename(f):
        shutil.copy(f, out)
        continue
    z = np.load(f, allow_pickle=True)
    d = {kk: np.array(z[kk]) for kk in z.files}
    k, w = d["k"], d["w"]
    re, im = np.array(d["ReS"], float), np.array(d["ImS"], float)
    s0, eta, mass, mu = float(d["sigma0"]), float(d["eta"]), float(d["mass"]), float(d["mu_dn"])
    dips = []
    for i in np.flatnonzero(k <= 8.0):
        wi, row = w[i], im[i]
        m = (wi > 50) & (wi < 300)
        c = float(wi[m][np.argmin(np.abs(row[m]))])
        win = np.abs(wi - c) < HALF
        new = np.where(win, F * row, row)
        re[i] += np.asarray(kk_pv_linear_at(wi, new - row, wi)).ravel()
        im[i] = new
        dips.append(c)
    g = np.abs(im) + eta
    x = w - (k[:, None] ** 2 / mass - mu) - (re - s0)
    d["A"] = g / np.pi / (x * x + g * g)
    d["ReS"], d["ImS"] = re, im
    np.savez(os.path.join(out, os.path.basename(f)), **d)
    print(f"righe corrette {len(dips)}, buca da w = {min(dips):.1f} a {max(dips):.1f}")
