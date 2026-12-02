#!/usr/bin/env python3
"""Da dove viene l'esponente di ImSigma(kF) (23 nov 2026): sullo stato convergito, Gamma^-1(Q, iO) - Gamma^-1(Q, 0) al pin Q* (cupola) e a
Q_FF (tangenza) con l'esponente locale in O, e K(O) = int Q dQ/(2 pi) Gamma(Q, iO) diviso per finestre in Q/Q_FF.  Linea di principio:
smorzamento lineare sull'anello Q* (cerchi di Fermi che si tagliano) -> ImSigma ~ w^(1/2); a Q_FF (tangenza) sottolineare -> 2/3.
Uso (da X_FFLO_SLIM, ricetta poliIR sorgente):  P=0.40 STATO=... TAB=... DELTA=1e-9 python3 test/integration_audit/delta0_anello.py"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import mini_sct as m
import sct_poli as sp

P = float(os.environ["P"])
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
z = np.load(os.environ["STATO"])
tu, td = sp.carica_stato(z, ku, kd)
q = np.unique(m.righe_q(mu, md))
TAB = os.environ["TAB"]
t0 = time.time()
if os.path.exists(TAB):
    tab = np.load(TAB)["tab"]
    assert tab.shape == (q.size, m.OMG.size)
else:
    tab = sp.tabella_pi(q, m.OMG, sp.Stato(tu, ku), sp.Stato(td, kd))
    np.savez(TAB, tab=tab, q=q, omg=m.OMG)
print(f"bolla in {time.time() - t0:.0f} s", flush=True)
info = sp.parte_gamma(tu, td, P, "max", tab=tab)
qm, imax, gin = sp._P["qm"], sp._P["imax"], sp._P["ginv"]
iff = int(np.argmin(abs(qm - qff)))
x = qm / qff
print(f"g {info['g']:+.5f}, Q*/Q_FF {x[imax]:.5f}, cupola {info['cupola']:.2f}e-5, delta {m.DELTA:g}")
print("statico Gamma^-1(Q, 0) attorno (Q/Q_FF: valore):")
for xx in (0.97, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.03, x[imax], 1.04, 1.05, 1.07, 1.1):
    j = int(np.argmin(abs(x - xx)))
    print(f"   {x[j]:.4f}  {gin[j, 0].real:+.3e}")
OD = np.geomspace(1e-12, 1.0, 37)
G = sp._gi_vec(OD)
Cl = sp._celle(G)
Qm = 0.5 * (qm[:-1] + qm[1:])
w = Qm / (2 * np.pi)
xs = Qm / qff
fin = {"<0.99": xs < 0.99, "0.99-1.012 (Q_FF)": (xs >= 0.99) & (xs < 1.012), "1.012-1.06 (anello Q*)": (xs >= 1.012) & (xs < 1.06),
       "1.06-2": (xs >= 1.06) & (xs < 2), ">2": xs >= 2}
K = {k: (Cl[:, s] * w[s][None, :]).sum(axis=1) for k, s in fin.items()}
dQs = G[:, imax] - gin[imax, 0].real
dQf = G[:, iff] - gin[iff, 0].real
a_s = np.gradient(np.log(np.abs(dQs)), np.log(OD))
a_f = np.gradient(np.log(np.abs(dQf)), np.log(OD))
print("\n   O       dGinv(Q*) re/im          esp   dGinv(Q_FF) re/im        esp  | " + " | ".join(f"{k}" for k in fin))
for i in range(0, OD.size, 2):
    print(f"   {OD[i]:.0e}  {dQs[i].real:+.2e} {dQs[i].imag:+.2e}  {a_s[i]:5.2f}   {dQf[i].real:+.2e} {dQf[i].imag:+.2e}  {a_f[i]:5.2f}  | "
          + " | ".join(f"{abs(K[k][i]):9.3e}" for k in fin))
