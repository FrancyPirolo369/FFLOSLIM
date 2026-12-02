#!/usr/bin/env python3
"""Aggiunge una run alle cache out/dos_tutto/dos_{up,dn}_tutto.npz (stessa griglia e ricetta di dos_dn_tutto.py: plot_dos.dos,
kref 64, Gamma 0.002, k <= 25, blocchi da 100 frequenze).  Uso (da X_FFLO_SLIM, sotto limite di memoria):
  systemd-run --user --scope -p MemoryMax=2G nice python3 test/integration_audit/dos_aggiungi.py P0p70_dfixpk"""
import glob
import sys

sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
from plot_dos import dos                                            # noqa: E402

run = sys.argv[1]
for spec, spin in (("up", "up"), ("dn", "down")):
    f = sorted(glob.glob(f"out/cluster/{run}/iter*/next_cubes/A_komega_spin{spin}_iter*.npz"))[-1]
    c = f"out/dos_tutto/dos_{spec}_tutto.npz"
    z = dict(np.load(c))
    nu = z["nu"]
    out = np.empty_like(nu)
    for i in range(0, nu.size, 100):
        out[i:i + 100], mu, _ = dos(f, nu[i:i + 100], 0.002, 64, 25.0)
    z[run], z["mu_" + run] = out, mu
    np.savez(c, **z)
    print(f"{run} {spec} {f.split('/')[-3]}: N(0) {np.interp(0, nu, out):.4f}  int_(nu<0) N {np.trapezoid(np.where(nu < 0, out, 0), nu):.4f} "
          f"(libero {mu / 2:.4f})  minimo per |nu|<0.05: {out[abs(nu) < 0.05].min():.4f}", flush=True)
