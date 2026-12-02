#!/usr/bin/env python3
"""Dati delle figure dell'articolo (29 nov), in out/figure_paper_20261129/dati (copie durevoli, la figura legge solo da li'):
  pi_statico_critici.npz  xs_<P>, p0_<P> = riga statica Pi(Q, 0) (unita' 1e-5) degli stati critici Matsubara M<P>poliKL.npz
  confronto_serie.npz     per le due serie a coupling fisso (pkA, G = 0.0952; gm150, g = -1.5), stati normali alla d* della radice
                          Matsubara: P, d, g Matsubara, g esatto rf (static_gamma), Z_sigma(kF, iw = 1e-4) e N_sigma(0) nei due codici,
                          gam_<spin>_<serie> = -Im D(kF, iw) Matsubara / rf su wgam.
Le N(nu) ad alta risoluzione (dati/dos/*.npz) le fa test/integration_audit/dos_cache_rf.py (una run per processo).
Uso (da X_FFLO_SLIM):  FFLO_pristinee/.venv/bin/python3 test/integration_audit/prepara_dati_paper.py"""
import glob
import json
import math
import os
import re
import sys

sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402

R = "out/report_20261103/mini_sct/"
OUT = "out/figure_paper_20261129/dati/"
os.makedirs(OUT, exist_ok=True)

o = {}
for p in ["0.10", "0.20", "0.30", "0.40", "0.50", "0.60", "0.75", "0.90"]:
    z = np.load(f"{R}M{p}poliKL.npz")
    o["xs_" + p], o["p0_" + p] = z["xs"], z["p0"]
np.savez(OUT + "pi_statico_critici.npz", **o)
print("scritto", OUT + "pi_statico_critici.npz")

import confronto_pipeline as cp                                     # noqa: E402  (azzera sys.argv)


def g_esatto(t, dd):
    righe = open(f"out/integration_audit/statico_rf_20261129/{t}.log").read().split("esatta(eta cube)")[-1].split("ESATTA:")[0]
    v = max(float(r.split()[2]) for r in righe.strip().splitlines() if len(r.split()) >= 3)
    return -4 * math.pi * (v + dd) - 0.5 * math.log(2)


WG = np.geomspace(1e-5, 100.0, 50)                 # rapporto dello smorzamento Matsubara / rf contro w (Fig. 3)
o = {"wgam": WG}
for suf, sfx in (("pkA", ""), ("gm150", "_gm150")):
    righe, gam = [], {"up": [], "dn": []}
    for d in sorted(glob.glob(f"out/cluster/P0p*_{suf}")):
        t = os.path.basename(d)
        P = float("0." + t.split("_")[0][3:])
        c = re.search(r"candidato (\S+)", open(f"{R}radice_P{P:.2f}{sfx}.esito").read()).group(1)
        gm = float([x for x in open(R + c + ".log") if "distanza" in x][-1].split("g stato ")[1].split()[0])
        dd = json.load(open(d + "/config.json"))["delta"]
        z = np.load(R + c + ".npz")
        nc = sorted(glob.glob(f"{d}/iter*/next_cubes"))[-1]
        dos = np.load(f"out/integration_audit/dos_rf_20261129/{t}.npz")
        r = [P, dd, gm, g_esatto(t, dd)]
        for spec, kf, cbn in (("up", np.sqrt(1 + P), "up"), ("dn", np.sqrt(1 - P), "down")):
            cb = cp.load_cube(glob.glob(f"{nc}/A_komega_spin{cbn}_iter*.npz")[0])
            w = np.array([1e-4])
            M_, P_ = cp.StatoM(z, spec, kf), cp.StatoP(cb, kf)
            gam[spec].append(M_.D(WG, [kf])[:, 0].imag / P_.D(WG, [kf])[:, 0].imag)
            r += [float(1 / (1 - cp.StatoM(z, spec, kf).D(w, [kf])[0, 0].imag / w[0])),
                  float(1 / (1 - cp.StatoP(cb, kf).D(w, [kf])[0, 0].imag / w[0])),
                  float(dos[f"N0m_{spec}"]), float(dos[f"N0rf_{spec}"])]
        righe.append(r)
        print(t, " ".join(f"{x:.5g}" for x in r), flush=True)
    o[suf] = np.array(righe)
    o[f"gam_up_{suf}"], o[f"gam_dn_{suf}"] = np.array(gam["up"]), np.array(gam["dn"])
o["colonne"] = np.array("P d g_M g_rf_esatto ZM_up ZP_up N0M_up N0P_up ZM_dn ZP_dn N0M_dn N0P_dn".split())
np.savez(OUT + "confronto_serie.npz", **o)
print("scritto", OUT + "confronto_serie.npz")
