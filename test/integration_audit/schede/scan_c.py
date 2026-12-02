#!/usr/bin/env python3
"""Termine spurio lineare in Sigma_up: dW/w = (W uscita - W ingresso) / w a w grande, indipendente da k, da stato pipeline.
Un solo passo, Gamma senza la parte da Sigma(k) per fare presto, solo due righe in k: serve a vedere quale manopola numerica lo cambia, non il valore assoluto.
Uso (radice di SLIM, griglie via env): scan_c.py P STATO.npz [W_CODA]   W_CODA = 1: W del partner che decade come 1/nu oltre l'ultimo nodo, invece di restare costante"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator

A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s

m = s.m
P, f = float(A[1]), A[2]
coda = len(A) > 3 and A[3] == "1"
t0 = time.time()
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
z = np.load(f)
tu, td = s.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku), s.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
WT, NKT = s.WT, s.NKT
s._G.update(mu=mu, md=md, tu=tu, td=td)
lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
q = np.unique(m.righe_q(mu, md))
with s.pool() as ex:
    tab = np.array(list(ex.map(s._pi, [(Q, O, lu, ld, mu, md) for Q in q for O in m.OMG], chunksize=4)), dtype=complex).reshape(q.size, m.OMG.size)
qm = m.maglia_q(mu, md, q)
p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
ref = float(p0.max())
ginv = np.empty((qm.size, m.OMG.size), dtype=complex)
sh = float(tu["d"][-1, NKT].real + td["d"][-1, NKT].real)
amin, oc = float(s.os.environ.get("A0_MIN", "1.0")), float(s.os.environ.get("G_OC", "1.0"))
for j in range(m.OMG.size):
    O = float(m.OMG[j])
    rq = np.log(np.maximum(q * q / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
    rm = np.log(np.maximum(qm * qm / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
    y = tab[:, j] + rq
    ginv[:, j] = PchipInterpolator(q, y.real)(qm) + 1j * PchipInterpolator(q, y.imag)(qm) - rm
ginv[:, 0] = ginv[:, 0].real + 1e-14j
s._G.update(qm=qm, ginv=ginv - ref - m.DELTA, lx=np.log(np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))))
dnu = s.tab_w(td, s.NUQ)
if coda:
    # dnu[nu, k]: oltre l'ultimo nodo in w la parte immaginaria decade invece di restare costante
    v = s.NUQ > WT[-1]
    dnu = dnu.copy()
    dnu[v] = dnu[v].real + 1j * dnu[v].imag * (WT[-1] / s.NUQ[v])[:, None]
ks = [ku, ku + 3.0]
with s.pool() as ex:
    ss = np.array(list(ex.map(s._sk, [(float(k), md, td["k"], dnu) for k in ks], chunksize=1)))
s00 = ss[0, 0]
n = NKT
j3 = int(np.argmin(np.abs(tu["k"] - (ku + 3.0))))
def riga(i, ji):
    o = -(ss[i, 1:] - s00).imag
    e = -tu["d"][:, ji].imag
    return " ".join(f"{(o[int(np.argmin(np.abs(WT - v)))] - e[int(np.argmin(np.abs(WT - v)))]) / v:+.4f}" for v in (8, 18, 41, 90, 200))
oo = -(ss[0, 1:] - s00).imag
basse = " ".join(f"{oo[int(np.argmin(np.abs(WT - v)))]:+.4f}" for v in (0.0325, 0.16, 0.35, 0.78, 3.8))
print(f"W_up kF a w .03 .16 .35 .78 3.8: {basse} | kF: {riga(0, n)} | kF+3: {riga(1, j3)} | R_up(200) esce {(ss[0, 1:] - s00).real[-1]:+.3f} entra {tu['d'][-1, n].real:+.3f} | {time.time() - t0:.0f} s", flush=True)
