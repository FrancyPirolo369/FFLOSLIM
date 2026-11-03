#!/usr/bin/env python3
"""ImGamma^-1 vicino a Omega = 0: tabella di produzione contro il conto esatto in Matsubara (28 ott).

Esatto (nessuna griglia in frequenza reale): Gamma^-1(Q, i nu) - Gamma^-1(Q, 0) = [S(Q, i nu) - S(Q, 0)]_Lambda=16 + coda
analitica oltre Lambda, con le G delle cube (out/integration_audit/impurity_limit/sigma_exact.py: task e la coda di
gamma_table).  Tabella: la stessa differenza dalla rappresentazione spettrale della ImGamma^-1 della tabella,
    Gamma^-1(i nu) - Gamma^-1(0) = (1/pi) int dW ImGamma^-1(W) [1/(W - i nu) - 1/W]
(oltre +420 ImGamma^-1 = 1/8, aggiunto in forma chiusa; sotto -420 zero).  A nu piccolo la differenza pesa ImGamma^-1 a
W ~ nu: lo scarto tabella - esatto misura l'errore sistematico della bolla vicino a Omega = 0.
Uso (radice di SLIM): python3 test/integration_audit/matsubara_dyn_check.py RUN IT [WORKERS]
   (cube = iter{IT-1}/next_cubes, tabella = iter{IT}/pairbuild/pair/pair_gamma_table.npz)"""
import os
import sys
from multiprocessing import Pool

run, it = sys.argv[1], int(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
os.environ["STATE"], os.environ["CUBE_IT"] = run, str(it - 1)
sys.path.insert(0, os.getcwd())
sys.path.insert(0, "out/integration_audit/impurity_limit")
import numpy as np

import sigma_exact as se

NUS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
QF = [0.0, 0.5, 1.0]


def exact_row(Q):
    Q, r = se.task((Q, [0.0] + NUS))
    L2 = se.LAMS[-1]
    Cp = Q * Q - se.MU_UP - se.MU_DN - se.SIGMA0_DN
    out = []
    for nu in NUS:
        dS = r[nu][L2] - r[0.0][L2]
        tail = -np.log((2 * L2 ** 2 + Cp - 1j * nu) / (2 * L2 ** 2 + Cp)) / (8 * np.pi)
        out.append(dS + tail)
    return Q, np.array(out)


def table_row(t, Q):
    q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
    IM = np.asarray(t["ImInvGamma"])                       # una lettura sola dell'npz
    j = min(max(int(np.searchsorted(q, Q)) - 1, 0), q.size - 2)
    fr = (Q - q[j]) / (q[j + 1] - q[j])
    im = (1 - fr) * IM[j] + fr * IM[j + 1]
    out = []
    for nu in NUS:
        ker = 1j * nu / (w * (w - 1j * nu))
        ker[np.abs(w) < 1e-14] = 0.0                      # ImGamma^-1(0) = 0: integrando finito
        # oltre l'ultimo nodo W_max ImGamma^-1 = 1/8 (continuo libero): (1/8 pi) int_{W_max}^inf i nu/(W (W - i nu)) dW
        out.append(np.trapezoid(im * ker, w) / np.pi - np.log(1 - 1j * nu / w[-1]) / (8 * np.pi))
    return np.array(out)


if __name__ == "__main__":
    t = np.load(f"out/cluster/{run}/iter{it:03d}/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
    qff = se.QFF
    Qs = [max(f * qff, 1e-4) for f in QF]
    with Pool(min(WORKERS, len(Qs))) as pool:
        ex = dict(pool.map(exact_row, Qs))
    P = (se.MU_UP - se.MU_DN) / (se.MU_UP + se.MU_DN)
    print(f"{run} (P {P:.2f}, sigma0_dn {se.SIGMA0_DN:+.2f}): Gamma^-1(Q, i nu) - Gamma^-1(Q, 0), parte reale e immaginaria [1e-5]")
    print("   nu          " + " ".join(f"{x:>17g}" for x in NUS))
    res = {}
    for f, Q in zip(QF, Qs):
        tb = table_row(t, Q)
        e = ex[Q]
        res[f] = (tb, e)
        print(f"   Q {f:.1f} qff esatto " + " ".join(f"{1e5 * v.real:+8.2f}{1e5 * v.imag:+8.2f}i" for v in e))
        print(f"            tabella" + " ".join(f"{1e5 * v.real:+8.2f}{1e5 * v.imag:+8.2f}i" for v in tb))
        print(f"            scarto " + " ".join(f"{1e5 * (a - b).real:+8.2f}{1e5 * (a - b).imag:+8.2f}i" for a, b in zip(tb, e)))
    np.savez(f"out/report_20261028/matsubara_dyn_{run}_it{it}.npz", nus=np.array(NUS), qf=np.array(QF),
             table=np.array([res[f][0] for f in QF]), exact=np.array([res[f][1] for f in QF]), P=P, sigma0=se.SIGMA0_DN)
