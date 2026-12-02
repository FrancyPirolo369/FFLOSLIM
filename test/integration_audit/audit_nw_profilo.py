#!/usr/bin/env python3
"""L'errore di quadratura in omega della bolla statica (NW) e' piatto in Q vicino al picco?  (18 nov 2026)
A d fisso lo stato dipende da Pi(Q,0) - max Pi - d: un errore additivo C costante in Q si cancella; a g fisso no.  Qui si calcola
Pi(Q,0) sulla maglia di produzione (stessa quadratura di tabella_pi: parte chiusa + resto, audit_gfisso_identity.static_table) per
UNO stato salvato, con il NW dell'ambiente, e si salva.  Con --confronta A.npz B.npz si legge DeltaPi(Q) = Pi_B - Pi_A e si misura
quanto DeltaPi(Q) - DeltaPi(Q*) varia nella zona dove Gamma^-1 e' entro K*d dal massimo (K = 1, 10, 100) e su tutto 0.5..2 Q_FF.
Solo colonna statica: la dipendenza da Omega non e' verificata.
Uso (radice di SLIM, sotto systemd-run, WORKERS=2):
  NW=280  python3 test/integration_audit/audit_nw_profilo.py --seed S.npz --P 0.45 --out /tmp/a.npz
  NW=4480 python3 test/integration_audit/audit_nw_profilo.py --seed S.npz --P 0.45 --out /tmp/b.npz
  python3 test/integration_audit/audit_nw_profilo.py --confronta /tmp/a.npz /tmp/b.npz --d 1e-4"""
import argparse
import os
import sys

sys.path.insert(0, "test/integration_audit")
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--seed")
ap.add_argument("--P", type=float)
ap.add_argument("--out")
ap.add_argument("--confronta", nargs=2)
ap.add_argument("--d", type=float, default=1e-4)
a = ap.parse_args()

if a.confronta:
    A, B = (np.load(f) for f in a.confronta)
    qm, qff = A["qm"], float(A["qff"])
    pA, pB = A["p0"], B["p0"]
    win = (qm > 0.5 * qff) & (qm < 2 * qff)
    iA = np.flatnonzero(win)[np.argmax(pA[win])]
    iB = np.flatnonzero(win)[np.argmax(pB[win])]
    dP = pB - pA
    print(f"NW {int(A['nw'])} -> {int(B['nw'])}: max Pi {pA[iA]:.10f} -> {pB[iB]:.10f} (Delta {pB[iB] - pA[iA]:+.3e}); "
          f"Q*/Q_FF {qm[iA] / qff:.5f} -> {qm[iB] / qff:.5f}")
    gi = pA[iA] - pA                                       # -Gamma^-1 a meno di d, con la bolla A
    for K in (1, 10, 100, 1000):
        z = win & (gi <= K * a.d)
        if z.sum() < 2:
            print(f"  zona Gamma^-1 entro {K:5d} d: {z.sum()} punti")
            continue
        v = dP[z] - dP[iA]
        print(f"  zona Gamma^-1 entro {K:5d} d (Q/Q_FF {qm[z].min() / qff:.4f}..{qm[z].max() / qff:.4f}, {z.sum()} punti): "
              f"DeltaPi - DeltaPi(Q*) in [{v.min():+.2e}, {v.max():+.2e}]  -> rispetto a d: [{v.min() / a.d:+.3f}, {v.max() / a.d:+.3f}]")
    v = dP[win] - dP[iA]
    print(f"  tutta la finestra 0.5..2 Q_FF: DeltaPi - DeltaPi(Q*) in [{v.min():+.2e}, {v.max():+.2e}]")
    sys.exit(0)

for k_, v_ in dict(WMAX="2e5", NOMG="32", OMG_MAX="600", NWT="70", WT_MAX="2000", NKT="44", KR="32", QMAX="60", NQL="12",
                   NQH="20", WIN_MIN="0", NWD="186", DPI_W="500", DPI_WMIN="1e-9", NUQMAX="1e7", NU="115", POLI_PASSO_O="1",
                   POLI_NQR_ALTE="24", SIG_EMAX="1e7", NSE="260", NSM="140", SIG_QUAD="simpson", SIG_LOG="1",
                   WORKERS="2").items():
    os.environ.setdefault(k_, v_)
import audit_gfisso_identity as au                                          # noqa: E402
sp = au.sp
P = a.P
ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
with np.load(a.seed) as z:
    tu = sp.sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
    td = sp.sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
q = np.unique(sp.m.righe_q(1 + P, 1 - P))
qm = sp.m.maglia_q(1 + P, 1 - P, q)
su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
ps = au.static_table(q, su, sd)
p0 = sp.PchipInterpolator(q, np.real(ps))(qm)
np.savez(a.out, qm=qm, p0=p0, qff=ku - kd, nw=int(os.environ.get("NW", "280")))
print(f"salvato {a.out}: NW {os.environ.get('NW')}, max Pi {p0[(qm > 0.5 * (ku - kd)) & (qm < 2 * (ku - kd))].max():.10f}")
