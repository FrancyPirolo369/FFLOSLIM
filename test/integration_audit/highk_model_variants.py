#!/usr/bin/env python3
"""Varianti del modello delle righe di Sigma oltre k_update_max (28 ott), prova a costo basso: quanto si muove la Thouless
esatta (test/static_gamma.py) se il modello cambia nelle direzioni che mostra la forza bruta
(test/integration_audit/sigma_rows_brute.py, 0.98 it8, righe 8.47 / 9.95 / 12.14).
  V1 (lato di buca): il polo di contatto stretto (larghezza eta) diventa una Lorentziana larga GAMMA_K * k con lo stesso
     peso e lo stesso centro (forza bruta: ramo largo ~50-80 centrato a ~-k^2);
  V2 (lato di particella): la riga di bordo traslata con la dispersione della molecola, (k^2 - k_u^2)/(2 m), invece di
     quella del minoritario libero (k^2 - k_u^2)/m (forza bruta: picco a ~k^2/2 + 6);
  V3: entrambe.
ReSigma += KK[ImSigma nuova - vecchia]; sigma0 invariato; A rifatta con Dyson.  L'altro spin copiato com'e'.
Uso (radice di SLIM): python3 test/integration_audit/highk_model_variants.py CARTELLA_CUBE SPIN VARIANTE CARTELLA_USCITA
[K_UPDATE=8] [GAMMA_K=2]"""
import glob
import os
import shutil
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.pair_gamma import kk_pv_linear_at

cdir, spin, var, out = sys.argv[1:5]
KU = float(sys.argv[5]) if len(sys.argv) > 5 else 8.0
GK = float(sys.argv[6]) if len(sys.argv) > 6 else 2.0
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
    iu = int(np.flatnonzero(k < KU - 1e-12)[-1])
    wu, imu = w[iu], im[iu]
    report = []
    for i in np.flatnonzero(k >= KU - 1e-12):
        wi, old = w[i], im[i].copy()
        new = old.copy()
        neg, pos = wi < 0, wi > 0
        if var in ("V1", "V3") and neg.any():
            wt = np.trapezoid(np.where(neg, old, 0.0), wi)                     # peso del lato di buca (<= 0)
            if wt < 0:
                c = float(wi[neg][np.argmin(old[neg])])
                gam = GK * float(k[i])
                lor = gam / np.pi / ((wi - c) ** 2 + gam ** 2)
                norm = np.trapezoid(np.where(neg, lor, 0.0), wi)
                new = np.where(neg, wt * lor / max(norm, 1e-300), new)
        if var in ("V2", "V3"):
            shift = (k[i] ** 2 - k[iu] ** 2) / (2.0 * mass)
            new = np.where(pos, np.minimum(np.interp(wi - shift, wu, np.where(wu > 0, imu, 0.0), left=0.0, right=float(imu[-1])), 0.0), new)
        dim = new - old
        re[i] += np.asarray(kk_pv_linear_at(wi, dim, wi)).ravel()
        im[i] = new
        report.append((float(k[i]), float(np.interp(0.0, wi, re[i] - np.array(z["ReS"])[i]))))
    g = np.abs(im) + eta
    x = w - (k[:, None] ** 2 / mass - mu) - (re - s0)
    d["A"] = g / np.pi / (x * x + g * g)
    d["ReS"], d["ImS"] = re, im
    np.savez(os.path.join(out, os.path.basename(f)), **d)
    sel = [r for r in report if r[0] < 16]
    print(f"{var} {spin}: righe cambiate {len(report)}; Delta ReSigma(k, 0) a k 8.5/10/12/15:",
          " ".join(f"{np.interp(x, [r[0] for r in sel], [r[1] for r in sel]):+.3f}" for x in (8.5, 10, 12, 15)))
print(out)
