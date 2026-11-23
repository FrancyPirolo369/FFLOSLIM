#!/usr/bin/env python3
"""Convergenza dell'integrale in O di Sigma (pannelli -e, w+e con NSE nodi; 0..w con NSM nodi) su uno stato ad alta P.
Solo poche w (WSEL), tabella di Pi gia' salvata (segno_wup.py).  Stampa W(k, w) = -Im[Sigma(k, iw) - Sigma(k, 0)] per ogni variante.
Uso (radice di SLIM, env del ciclo con WIN_MIN=0): conv_sigma.py P STATO.npz TABELLA_tab.npz
Env: VAR="130:70 260:70 130:140 ..." (NSE:NSM[:EMIN[:SIG_DIFF]]), WSEL="0.86 2.8 8.9 29 92" """
import os, sys, time
import numpy as np
A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s
import mini_sct as m
from scipy.interpolate import PchipInterpolator

P, f, ft = float(A[1]), A[2], A[3]
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
NKT = s.NKT
z = np.load(f)
tu = s.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
td = s.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
s._G.update(mu=mu, md=md, tu=tu, td=td)
c = np.load(ft)
q, tab = c["q"], c["loc"] + c["dp"]
qm = m.maglia_q(mu, md, q)
p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
ref = float(p0[np.flatnonzero(win)[int(np.argmax(p0[win]))]])
sh = float(tu["d"][-1, NKT].real + td["d"][-1, NKT].real)
g = np.empty((qm.size, m.OMG.size), dtype=complex)
for j in range(m.OMG.size):
    O = float(m.OMG[j])
    rq = np.log(np.maximum(q * q / 2 - (mu + md) + sh, 1.0) - 1j * O) / (8 * np.pi) if O >= 1.0 else 0.0
    rm = np.log(np.maximum(qm * qm / 2 - (mu + md) + sh, 1.0) - 1j * O) / (8 * np.pi) if O >= 1.0 else 0.0
    y = tab[:, j] + rq
    g[:, j] = PchipInterpolator(q, y.real)(qm) + 1j * PchipInterpolator(q, y.imag)(qm) - rm
g[:, 0] = g[:, 0].real + 1e-14j
s._G.update(qm=qm, ginv=g - ref - m.DELTA, lx=np.log(np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))))
WSEL = np.array([float(x) for x in os.environ.get("WSEL", "0.86 2.8 8.9 29 92").split()])
s._G["wt_sigma"] = WSEL
VAR = os.environ.get("VAR", "130:70 260:70 130:140 520:70 520:280 1040:280").split()
KS = [("up", 0.0), ("dn", 6.5)]
lavori = []
for sp, dk in KS:
    kf, mu_p, tp = (ku, md, td) if sp == "up" else (kd, mu, tu)
    dnu = s.tab_w(tp, s.NUQ)
    for v in VAR:
        lavori.append((sp, dk, v, kf + dk, mu_p, tp["k"], dnu))


def lavora(a):
    sp, dk, v, k, mu_p, kt, dnu = a
    p = v.split(":")
    os.environ.update(NSE=p[0], NSM=p[1], SIG_DIFF=p[3] if len(p) > 3 else "0", SIG_EMIN=p[2] if len(p) > 2 else "1e-10")
    t = time.time()
    return s._sk((float(k), mu_p, kt, dnu)), time.time() - t


t0 = time.time()
with s.pool() as ex:
    out = list(ex.map(lavora, lavori, chunksize=1))
print(f"P {P}: {len(lavori)} chiamate in {time.time() - t0:.0f} s;  W = -Im[Sigma(k, iw) - Sigma(k, 0)] a w = " + " ".join(f"{x:.3g}" for x in WSEL))
for a, (val, dt) in zip(lavori, out):
    W = -(val[1:] - val[0]).imag
    print(f"  {a[0]} k-kF {a[1]:3.1f}  NSE:NSM {a[2]:14s} ({dt:4.0f} s)  W " + " ".join(f"{x:+.5f}" for x in W), flush=True)
