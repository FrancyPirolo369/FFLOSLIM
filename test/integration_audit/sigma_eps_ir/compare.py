#!/usr/bin/env python3
"""Banco di Sigma a 4 stati (26 ott): scarto del motore dalla forza bruta, produzione (off) e cura (epsir), per riga e w.
Uso (dalla radice di SLIM): python3 test/integration_audit/sigma_eps_ir/compare.py"""
import glob
import os

import numpy as np

M = "out/report_20261026/sigma_multi"
for run in ("P0p50_d6m", "P0p75_d6m", "P0p85_cv", "P0p98_m68y"):
    for spin in ("down", "up"):
        fo, fe = f"{M}/engine_{run}_{spin}_off.npz", f"{M}/engine_{run}_{spin}_epsir.npz"
        if not (os.path.exists(fo) and os.path.exists(fe)):
            continue
        o, e = np.load(fo), np.load(fe)
        for f in sorted(glob.glob(f"{M}/brute_{run}_{spin}_k*.npz")):
            b = np.load(f)
            i = int(np.argmin(np.abs(o["k"] - float(b["k"]))))
            cells = []
            for wt, ref in zip(b["targets"], b["total"]):
                j = int(np.argmin(np.abs(o["w"] - wt)))
                cells.append((wt, ref, 100 * (o["im"][i, j] - ref) / abs(ref), 100 * (e["im"][i, j] - ref) / abs(ref)))
            print(f"{run} Sigma_{spin} k = {float(b['k']):.4f}:  " + "  ".join(
                f"w={wt:+.0e} [{ref:+.1e}] {po:+6.1f}% -> {pe:+5.1f}%" for wt, ref, po, pe in cells))
