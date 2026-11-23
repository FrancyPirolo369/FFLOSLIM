#!/usr/bin/env python3
"""Porta le cube finali di una run della pipeline nel formato di stato di sct_radiale: Sigma(k, iw) - Sigma(kF, 0) sulle sue griglie.
Serve a far ripartire il ciclo in Matsubara dallo stato delle frequenze reali, per vedere se resta li' o se ne va.
Uso (radice di SLIM): WT_MAX=.. NWT=.. KR=.. python3 .../schede/cubo_a_sk.py P RUN ITER USCITA.npz"""
import glob, sys
import numpy as np
A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s
from static_gamma import sigma_iw_rows, sigma_const, load_cube

P, run, it, out = float(A[1]), A[2], int(A[3]), A[4]
WT, NKT = s.WT, s.NKT
st = {}
for sp, nome, mu in (("u", "up", 1 + P), ("d", "down", 1 - P)):
    cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{nome}*.npz")[0])
    c, c1, _ = sigma_const(cb["w"], cb["ReS"], cb["ImS"])
    S = c[:, None] + 1j * c1[:, None] * WT[None, :] + sigma_iw_rows(cb["w"], cb["ImS"], WT) - cb["sigma0"]
    re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(cb["k"].size)]) - cb["sigma0"]
    kk = s.griglia_k(np.sqrt(mu))
    j = np.clip(np.searchsorted(cb["k"], kk) - 1, 0, cb["k"].size - 2)
    t = np.clip((kk - cb["k"][j]) / (cb["k"][j + 1] - cb["k"][j]), 0, 1)
    d = ((1 - t)[:, None] * S[j] + t[:, None] * S[j + 1]).T
    d0 = (1 - t) * re0[j] + t * re0[j + 1]
    r0 = float(d0[NKT])                     # il ciclo vuole Sigma(kF, 0) sottratta esattamente sul suo kF = sqrt(mu)
    print(f"{nome}: sigma0 cuba {float(cb['sigma0']):+.4f}, ReS(kF, 0) - sigma0 {r0:+.2e}, k cuba fino a {cb['k'][-1]:.2f}, griglia fino a {kk[-1]:.2f}, W(kF) a w = 1e-5, 1e-3, 1e-1: " + " ".join(f"{-d[int(np.argmin(np.abs(WT - v))), NKT].imag:.2e}" for v in (1e-5, 1e-3, 1e-1)))
    d = d - r0
    d = d.real + 1j * np.minimum(d.imag, 0.0)
    st["k" + sp], st["d" + sp], st["d0" + sp] = kk, d, (d0 - r0) + 0j
np.savez(out, wt=WT, **st, xs=np.array([1.0]), p0=np.array([0.0]), cupola=0.0, xtop=1.0, k=0)
print("scritto", out)
