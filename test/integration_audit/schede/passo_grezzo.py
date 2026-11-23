#!/usr/bin/env python3
"""Un passo di Sigma(k, iw) da uno stato sano, con W prima del taglio: dice se W < 0 nasce gia' dall'integrale o solo dalla retroazione del ciclo.
Uso (radice di SLIM, griglie via env come sct_mats.slurm): passo_grezzo.py P STATO.npz USCITA.npz"""
import sys
import numpy as np

A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s

P, f, out = float(A[1]), A[2], A[3]
ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
z = np.load(f)
ru, rd = s.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku), s.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
ou, od, info = s.passo(ru, rd, P, "max")
np.savez(out, wt=s.WT, ku=ou["k"], kd=od["k"], gu=ou["grezza"], gd=od["grezza"], iu=ru["d"], id=rd["d"], d0u=ou["d0"], d0d=od["d0"], xs=info["xs"], p0=info["p0"], g=info["g"], xtop=info["xtop"], cupola=info["cupola"])
print(f"P {P}: pin a {info['xtop']:.4f} Q_FF, cupola {info['cupola']:.1f}e-5, g ciclo {info['g']:+.4f}, W<0 up {ou['taglio']:.3f} dn {od['taglio']:.3f}, tempi {info['tempi']}")
w = s.WT
n = s.NKT
print("  w      | W_up entra   esce grezza | W_dn entra   esce grezza | R_up entra  esce | R_dn entra  esce")
for v in (1e-3, 1e-2, 0.05, 0.16, 0.4, 1, 3, 8, 18, 41, 90, 200):
    j = int(np.argmin(np.abs(w - v)))
    print(f" {w[j]:8.3g} | {-ru['d'][j, n].imag:9.4f} {-ou['grezza'][j, n].imag:10.4f} | {-rd['d'][j, n].imag:9.4f} {-od['grezza'][j, n].imag:10.4f} | {ru['d'][j, n].real:8.4f} {ou['grezza'][j, n].real:8.4f} | {rd['d'][j, n].real:8.3f} {od['grezza'][j, n].real:8.3f}", flush=True)
