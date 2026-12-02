#!/usr/bin/env python3
"""Sigma(k, iw) a k lontani da kF con la maglia in Q comune (SK_QREF=0) e con le celle in piu' attorno a Q = |k -+ kF_p| (SK_QREF=n).
Usa la tabella di Pi gia' salvata da segno_wup.py (USCITA_tab.npz).  Stampa, per ogni k: nodi in w con W < 0 e n(k) da 1/2 + 1/pi int Re G.
Uso (radice di SLIM, env del ciclo): sk_maglia.py P STATO.npz TABELLA_tab.npz"""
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
WT, NKT = s.WT, s.NKT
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
DK = (0.0, 0.05, 0.3, 1.0, 3.0, 6.5)
lavori = []
for sp, kf, mu_p, tp, mu_s in (("up", ku, md, td, mu), ("dn", kd, mu, tu, md)):
    dnu = s.tab_w(tp, s.NUQ)
    for nref in (0, int(os.environ.get("NREF", "40"))):
        for dk in DK:
            lavori.append((sp, nref, dk, kf + dk, mu_p, tp["k"], dnu, mu_s))


def lavora(a):
    sp, nref, dk, k, mu_p, kt, dnu, mu_s = a
    os.environ["SK_QREF"] = str(nref)
    return s._sk((float(k), mu_p, kt, dnu))


t0 = time.time()
with s.pool() as ex:
    out = list(ex.map(lavora, lavori, chunksize=1))
print(f"P {P}: {len(lavori)} chiamate in {time.time() - t0:.0f} s")
res = {}
for a, v in zip(lavori, out):
    res[(a[0], a[1], a[2])] = (a, v)
lw = np.log(WT)
for sp in ("up", "dn"):
    for nref in (0, int(os.environ.get("NREF", "40"))):
        s0 = res[(sp, nref, 0.0)][1][0]          # Sigma(kF, 0)
        riga = []
        for dk in DK:
            a, v = res[(sp, nref, dk)]
            k, mu_s = a[3], a[7]
            D = v[1:] - s0
            W, R = -D.imag, D.real
            lf = np.linspace(lw[0], lw[-1], 3000)
            wf = np.exp(lf)
            E = k * k - mu_s + PchipInterpolator(lw, R)(lf)
            G = wf + PchipInterpolator(lw, W)(lf)
            I = np.trapezoid(-E / (G * G + E * E) * wf, lf)
            lo = -np.sign(E[0]) * np.arctan(G[0] / max(abs(E[0]), 1e-300))
            hi = -np.sign(E[-1]) * (0.5 * np.pi - np.arctan(G[-1] / max(abs(E[-1]), 1e-300)))
            n = 0.5 + (I + lo + hi) / np.pi
            riga.append(f"k-kF {dk:3.2f}: W<0 {int(np.sum(W < 0)):2d}/{W.size} n {n:+.2e}" + (f" nk^4 {n * k ** 4:+.2f}" if dk > 1 else ""))
        print(f"{sp} SK_QREF {nref:3d} | " + " | ".join(riga))
