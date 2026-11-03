#!/usr/bin/env python3
"""Risoluzione della bolla senza sottrazione sotto |Omega| = 30 (3 nov): stesse cube, stessa ricetta, una famiglia di
griglie raddoppiata alla volta (p, reticolo eps/Omega, angolo, parte coerente) contro la base, righe Q = 0, qff/2, qff.
Stampa la variazione di ReGamma^-1(Q, 0) (e in g: 4 pi x) e, per bande di |Omega|, la variazione relativa di ImPi
(raffinata interpolata sui nodi Omega della base; mediana e 95-esimo percentile, |ImPi| > 1e-3 del massimo della banda).
Uso (dalla radice di SLIM): python3 test/integration_audit/res_grid_compare.py P030 P080"""
import os
import sys

import numpy as np

R = "out/report_20261103/res_grid"
FAM = ["p2", "lat2", "ang2", "coh2"]
BANDS = [(1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 0.1), (0.1, 1.0), (1.0, 30.0), (30.0, 100.0)]


def load(tag):
    t = np.load(f"{R}/{tag}/pair/pair_gamma_table.npz", allow_pickle=True)
    return {k: np.asarray(t[k]) for k in ("q", "omega", "ImPi", "ReInvGamma", "mu_up", "mu_dn")}


for P in sys.argv[1:]:
    b = load(f"{P}_base")
    qff = float(np.sqrt(b["mu_up"]) - np.sqrt(b["mu_dn"]))
    rows = [int(np.argmin(np.abs(b["q"] - f * qff))) for f in (0.0, 0.5, 1.0)]
    iw0 = int(np.argmin(np.abs(b["omega"])))
    print(f"===== {P}  (qff {qff:.4f}); bande di |Omega|: " + "  ".join(f"[{lo:g},{hi:g})" for lo, hi in BANDS))
    for fam in FAM:
        if not os.path.exists(f"{R}/{P}_{fam}/pair/pair_gamma_table.npz"):
            print(f"  {fam}: manca"); continue
        r = load(f"{P}_{fam}")
        for i in rows:
            j = int(np.argmin(np.abs(r["q"] - b["q"][i])))
            dre = r["ReInvGamma"][j, int(np.argmin(np.abs(r["omega"])))] - b["ReInvGamma"][i, iw0]
            cells = []
            for lo, hi in BANDS:
                m = (np.abs(b["omega"]) >= lo) & (np.abs(b["omega"]) < hi)
                x = b["ImPi"][i, m]
                y = np.interp(b["omega"][m], r["omega"], r["ImPi"][j])
                ok = np.abs(x) > 1e-3 * max(np.max(np.abs(x)) if x.size else 0.0, 1e-300)
                rel = np.abs(y[ok] - x[ok]) / np.abs(x[ok]) if ok.any() else np.array([np.nan])
                cells.append(f"{100 * np.median(rel):5.2f}/{100 * np.percentile(rel, 95):5.2f}")
            print(f"  {fam:5s} Q/qff {b['q'][i] / qff:4.2f}: dReG^-1(0) {1e5 * dre:+7.2f}e-5 (g {-4 * np.pi * dre:+.4f}) | "
                  f"ImPi % mediana/95%: " + "  ".join(cells))
