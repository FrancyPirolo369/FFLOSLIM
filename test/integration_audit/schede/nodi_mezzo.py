#!/usr/bin/env python3
"""Dipendenza da Omega di Pi sul disco, parte locale e dPi, con lo schema di nodi del pannello 0 < w < Omega scelto via env (MID_DEC, MID_EPS, NWD, NW).
Fisicamente Re[Pi(Q, iO) - Pi(Q, 0)] deve scendere in modo monotono con |O| (pesi spettrali positivi): un valore > 0 e' un errore numerico.
Uso (radice di SLIM): nodi_mezzo.py P STATO.npz"""
import os
import sys
import time

import numpy as np

A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s
import mini_sct as m

P, f = float(A[1]), A[2]
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
WT, NKT = s.WT, s.NKT
z = np.load(f)
tu = s.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
td = s.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
s._G.update(mu=mu, md=md, tu=tu, td=td)
lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
Qs = [x * qff for x in ([float(v) for v in os.environ['QS'].split()] if os.environ.get('QS') else (0.0009, 0.18, 0.46, 0.89, 1.0, 1.05))]
Os = [0.0] + [float(m.OMG[int(np.argmin(np.abs(m.OMG - v)))]) for v in ([float(v) for v in os.environ['OS'].split()] if os.environ.get('OS') else (6e-4, 5e-3, 5e-2, 0.4))]
t0 = time.time()
with s.pool() as ex:
    lo = np.array(list(ex.map(s._pi, [(Q, O, lu, ld, mu, md) for Q in Qs for O in Os]))).reshape(len(Qs), len(Os))
    dp = np.array(list(ex.map(s._dpi, [(Q, O) for Q in Qs for O in Os]))).reshape(len(Qs), len(Os))
cfg = " ".join(f"{k}={os.environ.get(k, '-')}" for k in ("MID_DEC", "OUT_DEC", "OUT_F", "NWD", "NW"))
print(f"== {cfg}  ({time.time() - t0:.0f} s)   Re[X(Q,iO) - X(Q,0)] in 1e-6, O = " + " ".join(f"{o:.1e}" for o in Os[1:]))
for Q, a, b in zip(Qs, lo, dp):
    da, db = 1e6 * (a[1:] - a[0]).real, 1e6 * (b[1:] - b[0]).real
    print(f"  Q/QFF {Q / qff:.4f}  loc " + " ".join(f"{v:+9.1f}" for v in da) + "  | dPi " + " ".join(f"{v:+9.1f}" for v in db)
          + "  | tot " + " ".join(f"{u + v:+8.1f}" for u, v in zip(da, db)), flush=True)
st = (lo[:, 0] + dp[:, 0]).real
print("  riga statica [1e-6, rispetto alla prima riga]: " + " ".join(f"{Q / qff:.2f}:{1e6 * (v - st[0]):+8.2f}" for Q, v in zip(Qs, st))
      , flush=True)
