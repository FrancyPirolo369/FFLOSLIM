#!/usr/bin/env python3
"""Da dove viene g ~ d^(1/4) a P fisso (26 nov 2026)?  Due stati Matsubara convergenti alla stessa P a d diversa (A lontano, B vicino
alla criticita'), e Pi(Q*, 0) ricalcolata in modo indipendente (integratore di static_gamma, come cupola_indipendente.py) con G costruite
da una D IBRIDA: D_B dappertutto tranne una regione (fascia di w, fascia di |k - kF|, una specie) dove si mette D_A.
quota = [Pi_ibrido - Pi_B] / [Pi_A - Pi_B] = parte dello spostamento della bolla al pin (cioe' di g: Delta g = -4 pi (Delta Pi + Delta d))
dovuta a quella regione di Sigma.  Se viene da w piccole vicino a kF: smorzamento a bassa energia che smussa la cuspide a tangenza
(fisica della SCT); se viene da k lontani o w alte: sospetto (buche di Matsubara lontano da kF).
Uso (radice di SLIM): P=0.45 A=...npz B=...npz python3 test/integration_audit/ibrido_dg.py"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

sys.argv = sys.argv[:1]
sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
import static_gamma as sg                                           # noqa: E402
import confronto_pipeline as cp                                     # noqa: E402

P = float(os.environ.get("P", "0.45"))
FA, FB = os.environ["A"], os.environ["B"]
XS = float(os.environ.get("QSTAR", "1.0249"))                       # Q*/Q_FF dei due stati
kfu, kfd = np.sqrt(1 + P), np.sqrt(1 - P)
qff = kfu - kfd
Q = XS * qff
za, zb = np.load(FA), np.load(FB)
M = {"A": (cp.StatoM(za, "up", kfu), cp.StatoM(za, "dn", kfd)), "B": (cp.StatoM(zb, "up", kfu), cp.StatoM(zb, "dn", kfd))}
w, wt = sg.omega_grid(wmin=float(os.environ.get("WMIN", "1e-12")), per_decade=int(os.environ.get("PER_DECADE", "40")))
lams = [6.0, 8.0]
kg = sg.fine_grid(np.array([0.0]), [kfu, kfd], max(lams) + qff + kfd + 0.5, lams, nwin=int(os.environ.get("NWIN", "60")))
BR = sg.breaks_for(Q, [kfu], [kfd])

TUTTO = lambda ww, kk, kf: np.ones((kk.size, ww.size), bool)
NIENTE = lambda ww, kk, kf: np.zeros((kk.size, ww.size), bool)


def fascia_w(lo, hi):
    return lambda ww, kk, kf: np.broadcast_to(((ww >= lo) & (ww < hi))[None, :], (kk.size, ww.size))


def fascia_k(lo, hi):
    return lambda ww, kk, kf: np.broadcast_to(((np.abs(kk - kf) >= lo) & (np.abs(kk - kf) < hi))[:, None], (kk.size, ww.size))


def e_(f1, f2):
    return lambda ww, kk, kf: f1(ww, kk, kf) & f2(ww, kk, kf)


VAR = [("A (tutto)", TUTTO, TUTTO), ("B (tutto)", NIENTE, NIENTE), ("solo up da A", TUTTO, NIENTE), ("solo dn da A", NIENTE, TUTTO)]
for lo, hi in ((0, 1e-4), (1e-4, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, 10), (10, np.inf)):
    f = fascia_w(lo, hi)
    VAR.append((f"w in [{lo:g}, {hi:g})", f, f))
for lo, hi in ((0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, np.inf)):
    f = fascia_k(lo, hi)
    VAR.append((f"|k-kF| in [{lo:g}, {hi:g})", f, f))
f = e_(fascia_w(0, 1e-2), fascia_k(0, 0.1))
VAR.append(("w < 1e-2 e |k-kF| < 0.1", f, f))
f = lambda ww, kk, kf: ~e_(fascia_w(0, 1e-2), fascia_k(0, 0.1))(ww, kk, kf)
VAR.append(("il resto (complemento)", f, f))


def G(spec, maschera, kk):
    kk = np.asarray(kk, float)
    i = 0 if spec == "up" else 1
    kf = kfu if spec == "up" else kfd
    DA, DB = M["A"][i].D(w, kk).T, M["B"][i].D(w, kk).T            # (nk, nw)
    D = np.where(maschera(w, kk, kf), DA, DB)
    return 1.0 / (1j * w[None, :] - (kk[:, None] ** 2 - kf * kf) - D)


def calcola(j):
    nome, mu_, md_ = VAR[j]
    t0 = time.time()
    gdn = G("dn", md_, kg)
    S = sg.S_of_Q(lambda pp: G("up", mu_, pp), gdn, kg, Q, lams, wt, w[-1], BR, nper=20)
    return j, {L: float(np.real(S[L])) for L in lams}, time.time() - t0


if __name__ == "__main__":
    print(f"P {P}: A = {os.path.basename(FA)}, B = {os.path.basename(FB)}, Q = {XS} Q_FF; griglia k {kg.size}, w {w.size} da "
          f"{w[0]:.0e}; {len(VAR)} varianti", flush=True)
    ris = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10")), mp_context=mp.get_context("fork")) as ex:
        for j, S, dt in ex.map(calcola, range(len(VAR))):
            ris[j] = S
            print(f"   {VAR[j][0]:28s} S(Q*) Lambda 6 {S[6.0]:+.7f}  Lambda 8 {S[8.0]:+.7f}   ({dt:.0f} s)", flush=True)
    for L in lams:
        sa, sb = ris[0][L], ris[1][L]
        print(f"\nLambda {L:g}: S_A - S_B = {sa - sb:+.6f}  -> Delta g (A - B) dalla bolla = -4 pi Delta S = {-4 * np.pi * (sa - sb):+.4f}")
        print("   quota = (S_ibrido - S_B) / (S_A - S_B):")
        for j in range(2, len(VAR)):
            print(f"     {VAR[j][0]:28s} {(ris[j][L] - sb) / (sa - sb):+.3f}")
        sw = sum((ris[j][L] - sb) for j in range(4, 11)) / (sa - sb)
        sk = sum((ris[j][L] - sb) for j in range(11, 17)) / (sa - sb)
        print(f"   somma fasce w {sw:+.3f}, somma fasce k {sk:+.3f}, up + dn {(ris[2][L] + ris[3][L] - 2 * sb) / (sa - sb):+.3f}")
    np.savez(os.environ.get("OUT", "out/integration_audit/ibrido_dg.npz"), nomi=np.array([v[0] for v in VAR]),
             s6=np.array([ris[j][6.0] for j in range(len(VAR))]), s8=np.array([ris[j][8.0] for j in range(len(VAR))]))
