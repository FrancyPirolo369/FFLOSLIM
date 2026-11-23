#!/usr/bin/env python3
"""Da dove viene W_up < 0 a kF ad alta P: Sigma_up(kF_up, iw) scomposta per fasce di Q, con e senza dPi, su uno stato salvato.
Sigma e' lineare in Gamma, quindi le fasce si sommano al totale: ogni fascia pesa solo le sue celle in Q (maschera_q in sct_radiale._sk).
Controlla anche il segno di Gamma^-1 alle Omega finite (deve restare < 0 e non sopra la riga statica).
Uso (radice di SLIM, stesse env del cluster): segno_wup.py P STATO.npz USCITA.txt"""
import os
import sys
import time

import numpy as np

A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s
import mini_sct as m
from scipy.interpolate import PchipInterpolator

P, f, out = float(A[1]), A[2], A[3]
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
WT, NKT = s.WT, s.NKT
z = np.load(f)
tu = s.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
td = s.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
s._G.update(mu=mu, md=md, tu=tu, td=td)
q = np.unique(m.righe_q(mu, md))
lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
cache = out.replace(".txt", "_tab.npz")
t0 = time.time()
if os.path.exists(cache):
    c = np.load(cache)
    loc, dp = c["loc"], c["dp"]
else:
    with s.pool() as ex:
        loc = np.array(list(ex.map(s._pi, [(Q, O, lu, ld, mu, md) for Q in q for O in m.OMG], chunksize=4)), dtype=complex).reshape(q.size, m.OMG.size)
        dp = np.array(list(ex.map(s._dpi, [(float(Q), float(O)) for Q in q for O in m.OMG], chunksize=4)), dtype=complex).reshape(q.size, m.OMG.size)
    np.savez(cache, q=q, loc=loc, dp=dp)
t1 = time.time()
lx = np.log(np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:])))


def costruisci(tab):
    """Come sct_radiale.passo: maglia, pin sul massimo, Gamma^-1 sulla maglia."""
    qm = m.maglia_q(mu, md, q)
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
    imax = np.flatnonzero(win)[int(np.argmax(p0[win]))]
    ref = float(p0[imax])
    sh = float(tu["d"][-1, NKT].real + td["d"][-1, NKT].real)
    amin, oc = float(os.environ.get("A0_MIN", "1.0")), float(os.environ.get("G_OC", "1.0"))
    g = np.empty((qm.size, m.OMG.size), dtype=complex)
    for j in range(m.OMG.size):
        O = float(m.OMG[j])
        rq = np.log(np.maximum(q * q / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
        rm = np.log(np.maximum(qm * qm / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
        y = tab[:, j] + rq
        g[:, j] = PchipInterpolator(q, y.real)(qm) + 1j * PchipInterpolator(q, y.imag)(qm) - rm
    g[:, 0] = g[:, 0].real + 1e-14j
    return qm, g - ref - m.DELTA, qm[imax] / qff


FASCE = [("Q < .5", 0, 0.5), (".5-.95", 0.5, 0.95), (".95-1.05", 0.95, 1.05), ("1.05-(ku+kd)", 1.05, (ku + kd) / qff),
         ("(ku+kd)-3", (ku + kd) / qff, 3.0), ("> 3", 3.0, 1e9)]
GS, NOMI, MASK = [], [], []
righe = []
for nome_t, tab in (("con dPi", loc + dp), ("senza dPi", loc)):
    qm, g, xpin = costruisci(tab)
    x = qm / qff
    # segno: Re Gamma^-1 alle Omega finite contro la riga statica
    sopra = np.real(g[:, 1:]) - np.real(g[:, :1])
    j, i = np.unravel_index(np.argmax(sopra.T), sopra.T.shape)
    righe.append(f"{nome_t}: pin a {xpin:.4f} Q_FF; max Re Gamma^-1 a Omega > 0: {np.max(np.real(g[:, 1:])):+.3e}; "
                 f"max [Re Gamma^-1(Q,iO) - Re Gamma^-1(Q,0)] = {sopra.T[j, i]:+.3e} a Q/Q_FF {x[i]:.4f}, Omega {m.OMG[j + 1]:.2e}")
    GS.append(g)
    MASK.append(1.0)
    NOMI.append((nome_t, "totale"))
    for nome_f, a, b in FASCE:
        GS.append(g)
        xm = 0.5 * (x[:-1] + x[1:])                                 # celle: centro in Q/Q_FF
        MASK.append(((xm >= a) & (xm < b)).astype(float))
        NOMI.append((nome_t, nome_f))
s._G.update(qm=qm, lx=lx)
dnu = s.tab_w(td, s.NUQ)


def lavora(i):
    s._G["ginv"] = GS[i]
    s._G["maschera_q"] = MASK[i]
    s._G.pop("h", None)
    return s._sk((float(ku), md, td["k"], dnu))


with s.pool() as ex:
    ss = list(ex.map(lavora, range(len(GS)), chunksize=1))
t2 = time.time()
sel = [int(np.argmin(np.abs(WT - v))) for v in (1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
with open(out, "w") as fo:
    def p(t=""):
        print(t, flush=True)
        fo.write(t + "\n")
    p(f"P {P}, stato {f}; tempi Pi+dPi {t1 - t0:.0f} s, Sigma {t2 - t1:.0f} s")
    for r in righe:
        p(r)
    p("W_up(kF, w) = -Im[Sigma(iw) - Sigma(0)], w = " + " ".join(f"{WT[j]:9.2e}" for j in sel))
    p(f"  {'stato in ingresso':28s}" + " ".join(f"{-tu['d'][j, NKT].imag:+9.4f}" for j in sel))
    for (nt, nf), v in zip(NOMI, ss):
        d = v[1:] - v[0]
        p(f"  {nt + ', ' + nf:28s}" + " ".join(f"{-d[j].imag:+9.4f}" for j in sel))
