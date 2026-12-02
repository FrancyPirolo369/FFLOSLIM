#!/usr/bin/env python3
"""La cupola (massimo di Pi(Q, 0) oltre Q_FF) degli stati Matsubara, ricalcolata in modo INDIPENDENTE dalla bolla di sct_poli
(24 nov 2026).  Stesso stato (G = 1/(iw - (k^2 - kF^2) - D(k, iw)), D dallo stato salvato con le spline di confronto_pipeline.StatoM),
ma Pi(Q, 0) con l'integratore di test/static_gamma.py: K(k1, k2) = (1/pi) int_0^inf Re[G_up(k1, iw) conj(G_dn(k2, iw))] dw su griglia
logaritmica, angolo in forma chiusa con K lineare in u = k2^2 (la tangenza a Q_FF e' esatta), p a pannelli con le rotture a kF e
|Q -+ kF_dn|.  Confronto con il profilo che sct_poli ha salvato nello stato (xs, p0 = 1e5 [Pi(Q, 0) - Pi(Q_FF, 0)]).
Uso (radice di SLIM): python3 test/integration_audit/cupola_indipendente.py STATO.npz P [--per-decade 40] [--nwin 60] [--wmin 1e-12]"""
import argparse
import os
import sys

_argv = sys.argv[1:]
sys.argv = sys.argv[:1]
sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
import static_gamma as sg                                           # noqa: E402
import confronto_pipeline as cp                                     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("stato")
ap.add_argument("P", type=float)
ap.add_argument("--per-decade", type=int, default=40)
ap.add_argument("--nwin", type=int, default=60)
ap.add_argument("--wmin", type=float, default=1e-12)
ap.add_argument("--lams", default="6:8")
ap.add_argument("--fl-sotto", type=float, default=0.0, help="se > 0: sotto questa w la D dello stato e' sostituita da un andamento lineare in w (liquido di Fermi) fra D(k,0) e D(k, i w_c)")
ap.add_argument("--qfr", default="0.98:0.99:0.995:0.999:1:1.001:1.005:1.01:1.02:1.03:1.035:1.04:1.05:1.07:1.1")
a = ap.parse_args(_argv)

P = a.P
kfu, kfd = np.sqrt(1 + P), np.sqrt(1 - P)
qff = kfu - kfd
z = np.load(a.stato)
Mu, Md = cp.StatoM(z, "up", kfu), cp.StatoM(z, "dn", kfd)
w, wt = sg.omega_grid(wmin=a.wmin, per_decade=a.per_decade)
lams = [float(x) for x in a.lams.split(":")]
kmax = max(lams) + qff + kfd + 0.5
kg = sg.fine_grid(np.array([0.0]), [kfu, kfd], kmax, lams, nwin=a.nwin)


def G(M, kk, kf):
    kk = np.asarray(kk, float)
    D = M.D(w, kk).T                                               # (nk, nw)
    if a.fl_sotto > 0:                                            # smorzamento da liquido di Fermi sotto w_c (prova causale)
        D0 = M.D(np.array([1e-14]), kk)[0][:, None]
        Dc = M.D(np.array([a.fl_sotto]), kk)[0][:, None]
        basso = (w < a.fl_sotto)[None, :]
        D = np.where(basso, D0 + (Dc - D0) * (w / a.fl_sotto)[None, :], D)
    return 1.0 / (1j * w[None, :] - (kk[:, None] ** 2 - kf * kf) - D)


gdn = G(Md, kg, kfd)
gup_fn = lambda pp: G(Mu, pp, kfu)
print(f"{os.path.basename(a.stato)}  P {P}: griglia fine {kg.size} nodi, {w.size} frequenze da {a.wmin:g}, "
      f"per decade {a.per_decade}, nwin {a.nwin}, Lambda {lams}" + (f", LIQUIDO DI FERMI sotto w = {a.fl_sotto:g}" if a.fl_sotto > 0 else ""), flush=True)
qs = [float(x) * qff for x in a.qfr.split(":")]
S = {}
for Q in qs:
    S[Q] = sg.S_of_Q(gup_fn, gdn, kg, Q, lams, wt, w[-1], sg.breaks_for(Q, [kfu], [kfd]), nper=20)
iq = min(qs, key=lambda x: abs(x - qff))
xs, p0 = z["xs"], z["p0"]
print("1e5 [Pi(Q,0) - Pi(Q_FF,0)]  (Pi di sct_poli = S + cost, ReGamma^-1 = 1/g + S):   indipendente per Lambda " + " ".join(f"{L:g}" for L in lams) + "   |  sct_poli (stato)")
for Q in qs:
    ind = [1e5 * (S[Q][L] - S[iq][L]) for L in lams]
    sp = float(np.interp(Q / qff, xs, p0))
    print(f"   Q/qff {Q / qff:6.4f}:   " + "  ".join(f"{v:+9.3f}" for v in ind) + f"   |  {sp:+9.3f}")
L = lams[-1]
j = int(np.argmax([(S[Q][L] - S[iq][L]) for Q in qs]))
print(f"massimo indipendente (Lambda {L:g}) a Q/qff {qs[j] / qff:.4f}: cupola {1e5 * (S[qs[j]][L] - S[iq][L]):.3f}e-5;  "
      f"sct_poli: {float(z['cupola']):.3f}e-5 a {float(z['xtop']):.4f}")
