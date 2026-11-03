#!/usr/bin/env python3
"""Righe di Sigma a forza bruta al posto del modello nelle cube (28 ott, prova offline per la Thouless esatta).

Per ogni riga calcolata da test/integration_audit/sigma_rows_brute.py (file npz con chiavi kNN.NNNN -> colonne
w, ImSigma forza bruta, ImSigma della cuba):
  - ImSigma sulla griglia della riga = forza bruta interpolata linearmente fra i punti calcolati, dentro il loro campo;
    fuori resta quella della cuba;
  - ReSigma += KK[ImSigma nuova - ImSigma vecchia] (lineare: costanti e code della cuba restano come erano);
  - sigma0 invariato (le righe vicino a kF non si toccano), A rifatta con Dyson come test/dress_seed.py.
La cuba dell'altro spin viene copiata com'e'.
Uso (radice di SLIM): python3 test/integration_audit/replace_rows_cube.py CARTELLA_CUBE FILE_BRUTE SPIN CARTELLA_USCITA"""
import glob
import os
import shutil
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.pair_gamma import kk_pv_linear_at

cdir, bfile, spin, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(cdir, "A_komega_spin*_iter*.npz"))):
    if f"spin{spin}_" not in os.path.basename(f):
        shutil.copy(f, out)
        continue
    z = np.load(f, allow_pickle=True)
    d = {kk: np.array(z[kk]) for kk in z.files}
    k, w = d["k"], d["w"]
    re, im = np.array(d["ReS"], float), np.array(d["ImS"], float)
    s0, eta, mass = float(d["sigma0"]), float(d["eta"]), float(d["mass"])
    mu = float(d["mu_up"] if spin == "up" else d["mu_dn"])
    b = np.load(bfile, allow_pickle=True)
    rows = []
    for key in b.files:
        arr = np.asarray(b[key])
        kb = float(key[1:])
        i = int(np.argmin(np.abs(k - kb)))
        wb, ib = arr[:, 0], np.minimum(arr[:, 1], 0.0)
        o = np.argsort(wb)
        wb, ib = wb[o], ib[o]
        wi = w[i]
        inside = (wi >= wb[0]) & (wi <= wb[-1])
        new = np.where(inside, np.interp(wi, wb, ib), im[i])
        dim = new - im[i]
        dre = np.asarray(kk_pv_linear_at(wi, dim, wi)).ravel()
        rows.append((k[i], float(np.interp(0.0, wi, dre)), float(np.abs(dim).max())))
        re[i] += dre
        im[i] = new
    g = np.abs(im) + eta
    x = w - (k[:, None] ** 2 / mass - mu) - (re - s0)
    d["A"] = g / np.pi / (x * x + g * g)
    d["ReS"], d["ImS"] = re, im
    np.savez(os.path.join(out, os.path.basename(f)), **d)
    for kr, d0, mx in sorted(rows):
        print(f"  {spin} k {kr:7.3f}: Delta ReSigma(k, 0) {d0:+8.3f}, max |Delta ImSigma| {mx:.3g}")
print(out)
