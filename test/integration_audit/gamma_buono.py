#!/usr/bin/env python3
"""Gamma(Q, iOmega) di uno stato del run "buono" (11 nov 2026): la bolla Pi(Q, iOmega) dello stato sulle righe Q e i nodi Omega del
ciclo (sct_poli.tabella_pi, stesse impostazioni del run: passarle nell'ambiente), Gamma^-1 = Pi - Pi(Q_pin, 0) - delta come in passo().
Salva out/matsubara_buono/gamma_<tag>.npz con q, omg, pi (bolla), ginv (Gamma^-1 sulle righe), ref, qpin, qff, delta.
Uso (da X_FFLO_SLIM): python3 test/integration_audit/gamma_buono.py M0.75poliKL   (env della griglia del run)"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.interpolate import PchipInterpolator
import mini_sct as m, sct_radiale as sr, sct_poli as sp

R = os.environ.get("GB_R", "out/report_20261103/mini_sct")
OUT = os.environ.get("GB_OUT", "out/matsubara_buono")
os.makedirs(OUT, exist_ok=True)
for tag in sys.argv[1:]:
    P = float(tag[1:5])
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    z = np.load(f"{R}/{tag}.npz")
    tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
    td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
    su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
    sp._P.update(su=su, sd=sd)
    q = np.unique(m.righe_q(mu, md))
    t0 = time.time()
    tab = sp.tabella_pi(q, m.OMG, su, sd)
    qm = m.maglia_q(mu, md, q)
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    qff = ku - kd
    win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
    imax = np.flatnonzero(win)[int(np.argmax(p0[win]))]
    ref = float(p0[imax])
    ginv = tab - ref - m.DELTA
    np.savez(f"{OUT}/gamma_{tag}.npz", q=q, omg=m.OMG, pi=tab, ginv=ginv, ref=ref, qpin=float(qm[imax]), qff=qff, delta=m.DELTA, P=P)
    print(f"{tag}: bolla {q.size}x{m.OMG.size} in {time.time() - t0:.0f} s, Q_pin {qm[imax]:.4f} = {qm[imax] / qff:.4f} Q_FF, "
          f"Gamma^-1(Q_pin, 0) = {float(np.interp(qm[imax], q, ginv[:, 0].real)):+.2e}", flush=True)
