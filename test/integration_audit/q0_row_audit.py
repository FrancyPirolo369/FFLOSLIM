#!/usr/bin/env python3
"""Riga Q = 0 della bolla contro l'estrapolazione pari (a + b Q^2) delle righe Q > 0 piu' vicine, per componente
(ImPi totale, residuo a griglia, parte coerente QPxQP analitica) e per banda di Omega.  Poi l'effetto sulla KK:
ReGamma^-1(0, 0) dalla tabella di coppia contro la stessa estrapolazione.
Uso: python3 test/integration_audit/q0_row_audit.py PAIRBUILD_DIR [n_righe_fit=3]"""
import sys

import numpy as np

pb = sys.argv[1]
nf = int(sys.argv[2]) if len(sys.argv) > 2 else 3
z = np.load(f"{pb}/impi/impi_table.npz", allow_pickle=True)
q, w = z["q"], z["omega"]
qff = np.sqrt(float(z["mu_up"])) - np.sqrt(float(z["mu_dn"]))
i0 = int(np.argmin(q))
nz = np.flatnonzero(q > 1e-12)[:nf]
print(f"Q = 0 contro le righe Q/qff = {np.round(q[nz] / qff, 5)}  (fit a + b Q^2)")
A = np.vstack([np.ones(nz.size), q[nz] ** 2]).T


def extrap(M):
    c, *_ = np.linalg.lstsq(A, M[nz], rcond=None)
    return c[0]


bands = [(-np.inf, -10), (-10, -1), (-1, -0.01), (-0.01, 0.01), (0.01, 1), (1, 10), (10, 100), (100, np.inf)]
for key in ("ImPi", "ImPiResidual", "ImPiQPLorAddback", "ImPiFull"):
    M = np.asarray(z[key])
    d = M[i0] - extrap(M)
    print(f"{key:18s} max|dev| {np.nanmax(np.abs(d)):.3e}  at Omega {w[np.nanargmax(np.abs(d))]:+.5g}")
    s = []
    for lo, hi in bands:
        m = (w > lo) & (w <= hi)
        # peso della KK a Omega = 0: int dOmega ImPi / Omega
        s.append(np.trapezoid(np.where(m, d / np.where(np.abs(w) > 1e-12, w, np.inf), 0.0), w) / np.pi)
    print("   KK peso per banda (1/pi int d/Omega):", " ".join(f"[{lo:g},{hi:g}] {v:+.2e}" for (lo, hi), v in zip(bands, s)))
t = np.load(f"{pb}/pair/pair_gamma_table.npz", allow_pickle=True)
qt, wt = t["q"], t["omega"]
iw = int(np.argmin(np.abs(wt)))
R = np.asarray(t["ReInvGamma"])[:, iw]
nzt = np.flatnonzero(qt > 1e-12)[:nf]
c, *_ = np.linalg.lstsq(np.vstack([np.ones(nzt.size), qt[nzt] ** 2]).T, R[nzt], rcond=None)
print(f"ReGamma^-1(0,0) tabella {R[int(np.argmin(qt))]:+.6e}  estrapolato {c[0]:+.6e}  scarto {R[int(np.argmin(qt))] - c[0]:+.2e}")
