#!/usr/bin/env python3
"""Da dove viene lo scarto in g fra frequenze reali e Matsubara ALLA STESSA d (30 nov 2026; utente: "la correzione deve essere migliore
convergenza o negli integrali")?  Stessa idea di ibrido_dg.py: Pi(Q*, 0) ricalcolata in modo indipendente (integratore di static_gamma) con
G costruite da una D IBRIDA, D_B dappertutto tranne una regione dove si mette D_A.
  A = stato Matsubara (sct_poli, d*), B = stato in frequenze reali alla stessa d (ultima cuba della run), portato sull'asse immaginario
  con la trasformata spettrale ESATTA delle righe della cuba (static_gamma.sigma_iw_rows) e tabulato su (k delle righe, w) con spline in
  (k, ln w) come lo stato Matsubara.
quota = [S_ibrido - S_B] / [S_A - S_B]: parte dello scarto Delta g = -4 pi Delta S dovuta a quella regione di Sigma.
Uso (radice di SLIM): P=0.45 A=out/report_20261103/mini_sct/M0.45...npz RUN=P0p45_pkA [QSTAR=1.025] python3 test/integration_audit/ibrido_rf_mats.py"""
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

sys.argv = sys.argv[:1]
sys.path[:0] = ["test", "test/integration_audit"]
import numpy as np                                                  # noqa: E402
from scipy.interpolate import RectBivariateSpline, CubicSpline      # noqa: E402
import static_gamma as sg                                           # noqa: E402
import confronto_pipeline as cp                                     # noqa: E402

P = float(os.environ.get("P", "0.45"))
FA, RUN = os.environ["A"], os.environ["RUN"]
kfu, kfd = np.sqrt(1 + P), np.sqrt(1 - P)
qff = kfu - kfd
XS = float(os.environ.get("QSTAR", "1.025"))
Q = XS * qff
WT = np.geomspace(1e-7, 2000.0, 91)


class StatoPtab:
    """stato in frequenze reali sull'asse immaginario, tabulato sulle righe della cuba: D(k, iw) = Sigma(k, iw) - Sigma(kF, 0)"""

    def __init__(self, cubo, kf):
        cb = sg.load_cube(cubo)
        self.kf = kf
        k = cb["k"]
        re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(k.size)]) - cb["sigma0"]
        S = sg.sigma_iw_rows(cb["w"], cb["ImS"], np.concatenate(([1e-9], WT)))
        D = S[:, 1:] - S[:, :1].real + re0[:, None]                         # come confronto_pipeline.StatoP
        self.k, self.d0 = k, re0
        lw = np.log(WT)
        self.sr = RectBivariateSpline(k, lw, D.real, kx=3, ky=3, s=0)
        self.si = RectBivariateSpline(k, lw, D.imag, kx=3, ky=3, s=0)
        self.c0 = CubicSpline(k, re0)

    def D(self, w, k):
        w, k = np.atleast_1d(w), np.atleast_1d(k)
        lx = np.log(np.clip(w, WT[0], WT[-1]))
        kk = np.clip(k, self.k[0], self.k[-1])
        K, X = np.broadcast_arrays(kk[None, :], lx[:, None])
        d = self.sr.ev(K, X) + 1j * self.si.ev(K, X)
        lo = w < WT[0]
        if lo.any():
            f = (w[lo] / WT[0])[:, None]
            d0 = self.c0(kk)[None, :]
            d[lo] = d0 + (d[lo] - d0) * f
        return d


za = np.load(FA)
it = cp.ultima_iter(RUN)
cub = {s: glob.glob(f"out/cluster/{RUN}/iter{it:03d}/next_cubes/A_komega_spin{s}_iter*.npz")[0] for s in ("up", "down")}
t0 = time.time()
M = {"A": (cp.StatoM(za, "up", kfu), cp.StatoM(za, "dn", kfd)), "B": (StatoPtab(cub["up"], kfu), StatoPtab(cub["down"], kfd))}
print(f"stato rf tabulato in {time.time() - t0:.0f} s", flush=True)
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


def statica(ww, kk, kf):                                          # solo la parte statica: w sotto il primo nodo (D -> D(k, 0))
    return np.broadcast_to((ww < 1e-6)[None, :], (kk.size, ww.size))


VAR = [("A = Matsubara (tutto)", TUTTO, TUTTO), ("B = freq. reali (tutto)", NIENTE, NIENTE), ("solo up da A", TUTTO, NIENTE),
       ("solo dn da A", NIENTE, TUTTO)]
for lo, hi in ((0, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, 10), (10, 100), (100, np.inf)):
    f = fascia_w(lo, hi)
    VAR.append((f"w in [{lo:g}, {hi:g})", f, f))
for lo, hi in ((0, 0.03), (0.03, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, np.inf)):
    f = fascia_k(lo, hi)
    VAR.append((f"|k-kF| in [{lo:g}, {hi:g})", f, f))
for lo, hi in ((0, 1e-2), (1e-2, 1), (1, np.inf)):                # minoritario solo, per fasce di w
    f = fascia_w(lo, hi)
    VAR.append((f"dn, w in [{lo:g}, {hi:g})", NIENTE, f))
for lo, hi in ((0, 0.3), (0.3, 1), (1, 3), (3, np.inf)):          # minoritario solo, per fasce di k
    f = fascia_k(lo, hi)
    VAR.append((f"dn, |k-kF| in [{lo:g}, {hi:g})", NIENTE, f))


def G(spec, maschera, kk):
    kk = np.asarray(kk, float)
    i = 0 if spec == "up" else 1
    kf = kfu if spec == "up" else kfd
    DA, DB = M["A"][i].D(w, kk).T, M["B"][i].D(w, kk).T
    D = np.where(maschera(w, kk, kf), DA, DB)
    return 1.0 / (1j * w[None, :] - (kk[:, None] ** 2 - kf * kf) - D)


def calcola(j):
    nome, mu_, md_ = VAR[j]
    t1 = time.time()
    gdn = G("dn", md_, kg)
    S = sg.S_of_Q(lambda pp: G("up", mu_, pp), gdn, kg, Q, lams, wt, w[-1], BR, nper=20)
    return j, {L: float(np.real(S[L])) for L in lams}, time.time() - t1


if __name__ == "__main__":
    print(f"P {P}: A = {os.path.basename(FA)}, B = {RUN} it{it}; Q = {XS} Q_FF; griglia k {kg.size}, w {w.size}; {len(VAR)} varianti",
          flush=True)
    ris = {}
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "10")), mp_context=mp.get_context("fork")) as ex:
        for j, S, dt in ex.map(calcola, range(len(VAR))):
            ris[j] = S
            print(f"   {VAR[j][0]:28s} S(Q*) Lambda 6 {S[6.0]:+.7f}  Lambda 8 {S[8.0]:+.7f}   ({dt:.0f} s)", flush=True)
    for L in lams:
        sa, sb = ris[0][L], ris[1][L]
        print(f"\nLambda {L:g}: S_A - S_B = {sa - sb:+.6f}  ->  g_Mats - g_rf dalla bolla = -4 pi (S_A - S_B) = {-4 * np.pi * (sa - sb):+.4f}")
        print("   quota = (S_ibrido - S_B) / (S_A - S_B):")
        for j in range(2, len(VAR)):
            print(f"     {VAR[j][0]:28s} {(ris[j][L] - sb) / (sa - sb):+.3f}")
    np.savez(os.environ.get("OUT", f"out/integration_audit/ibrido_dg/rf_mats_P{P:.2f}.npz"), nomi=np.array([v[0] for v in VAR]),
             s6=np.array([ris[j][6.0] for j in range(len(VAR))]), s8=np.array([ris[j][8.0] for j in range(len(VAR))]))
