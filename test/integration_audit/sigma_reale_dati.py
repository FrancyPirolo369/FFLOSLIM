#!/usr/bin/env python3
"""-Im Sigma^R_dn(k_F, omega > 0) dalle cube in frequenze reali (righe in k attorno a k_F interpolate, come
sigma_minoritario.reali), ricampionata in log fra 1e-4 e 1.  Critico: P0p40_L6tM (ricetta buona, pin al massimo); normali a
coupling fisso: P0p50_dfixg (convergente), P0p60_dfixg.  Salva out/figure_prl_20261120/dati/sigma_reale.npz.  Uso (da X_FFLO_SLIM)."""
import glob
import re
import sys

sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
from static_gamma import load_cube                                  # noqa: E402

wr = np.geomspace(1e-4, 1.0, 41)
o = dict(w=wr)
for chiave, run in (("crit", "P0p40_L6tM"), ("p050", "P0p50_dfixg"), ("p060", "P0p60_dfixg")):
    f = sorted(glob.glob(f"out/cluster/{run}/iter*/next_cubes/A_komega_spindown*.npz"))[-1]
    cb = load_cube(f)
    kd = np.sqrt(cb["mu_dn"])
    i = int(np.clip(np.searchsorted(cb["k"], kd) - 1, 0, cb["k"].size - 2))
    t = (kd - cb["k"][i]) / (cb["k"][i + 1] - cb["k"][i])
    y = np.zeros_like(wr)
    for j, c in ((i, 1 - t), (i + 1, t)):
        w, im = cb["w"][j], cb["ImS"][j]
        p = w > 0
        y += c * np.exp(np.interp(np.log(wr), np.log(w[p]), np.log(np.maximum(-im[p], 1e-300))))
    o[f"y_{chiave}"] = y
    o[f"it_{chiave}"] = int(re.search(r"iter(\d+)", f).group(1))
    fit = []
    for a, b in ((1e-4, 1e-3), (3e-4, 3e-3), (1e-3, 1e-2)):
        m = (wr >= a * 0.999) & (wr <= b * 1.001)
        fit.append(np.polyfit(np.log(wr[m]), np.log(y[m]), 1)[0])
    e = np.gradient(np.log(y), np.log(wr))
    print(f"{chiave} {run} it{o['it_' + chiave]}: alfa 1e-4..1e-3 {fit[0]:.2f}  3e-4..3e-3 {fit[1]:.2f}  1e-3..1e-2 {fit[2]:.2f}"
          f"  | locale a 1e-4/1e-3/1e-2/1e-1: " + " ".join(f"{np.interp(np.log(x), np.log(wr), e):.2f}" for x in (1e-4, 1e-3, 1e-2, 1e-1)))
np.savez("out/figure_prl_20261120/dati/sigma_reale.npz", **o)
