#!/usr/bin/env python3
"""N_sigma(nu) di una run in frequenze reali dall'ultima cuba (plot_dos.dos, kref 64, allargamento 0.002), salvata come cache per
figura_prl.py / figura_slide_sct.py (stesso formato delle cache del 20 nov).
Uso (da X_FFLO_SLIM): python3 test/integration_audit/dos_cache_rf.py RUN_DIR OUT.npz P"""
import glob
import os
import re
import sys

sys.path.insert(0, "test")
import numpy as np                                                  # noqa: E402
from plot_dos import dos                                            # noqa: E402

run, out, P = sys.argv[1].rstrip("/"), sys.argv[2], float(sys.argv[3])
NU = np.arange(-2.0, 2.0 + 1e-9, 0.002)
o = dict(P=P, nu=NU, kref=64, run=os.path.basename(run))
log = open(f"{run}/loop.log", errors="replace").read() if os.path.exists(f"{run}/loop.log") else ""
o["conv"] = "CONVERGENZA:" in log or os.path.exists(f"{run}/CONVERGED")
for spin, spec in (("down", "dn"), ("up", "up")):
    f = sorted(glob.glob(f"{run}/iter*/next_cubes/A_komega_spin{spin}_iter*.npz"))[-1]
    o["it"] = int(re.search(r"iter(\d+)", f).group(1))
    N, _, _ = dos(f, NU, 0.002, 64, 8.0)
    o[f"N_{spec}"] = N
    o[f"N0rf_{spec}"] = float(np.interp(0.0, NU, N))
np.savez(out, **o)
print(f"P {P}: it {o['it']} conv {o['conv']}  N0 dn {o['N0rf_dn']:.4f} up {o['N0rf_up']:.4f}")
