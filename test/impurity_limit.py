"""Limite P -> 1 (una sola impurita' minoritaria) del criterio di Thouless, in tre teorie a T = 0, 2D, masse uguali.

Unita': kF_up = 1, eps_k = k^2, E_F_up = 1, sum_k = int d^2k/(2pi)^2.  Accoppiamento x = E_B/E_F_up; nella
normalizzazione della pipeline (mu_avg = 1, mu_up = 1 + P) a P = 1 vale g = 1/2 ln(E_B/2 mu_avg) = 1/2 ln x.
Energie assolute misurate dal mare di Fermi maggioritario; l'impurita' nuda a riposo ha energia 0.

T-matrice con impurita' NUDA e mare di Fermi maggioritario (forma chiusa, Z sotto soglia):
    Gamma0^-1(Q, Z) = 1/(8 pi) ln{ 2 E_B / [ sqrt(4 - 4Z + (Q^2 - Z)^2) + 2 - Z ] }
polo (molecola nuda bloccata da Pauli):  Z_M(Q) = [4 + Q^4 - 4 (E_B - 1)^2] / (4 E_B + 2 Q^2).
Fase normale: Gamma^-1(Q, mu_up + mu_dn) < 0 per ogni Q; Thouless: max_Q Gamma^-1(Q, mu_up + mu_dn) = 0.

  NSCT : impurita' nuda nella bolla, mu_dn = E_pol di Chevy  ->  T(Q) = Gamma0^-1(Q, 1 + E_pol)
  MSCT : impurita' nuda spostata della costante Sigma0 = E_pol (polo a mu_dn)  ->  T(Q) = Gamma0^-1(Q, 1)
  SCT  : impurita' vestita autoconsistente nella bolla (parte B), energie spostate dal fondo E_0 dello spettro:
         G(p,w) = 1/(w + E_0 - p^2 - S(p,w)),  S(p,w) = sum_{|q|<1} Gamma(|p+q|, w + q^2),  E_0 = S(0,0),
         Gamma^-1(Q,Z) = Gamma0^-1(Q, Z + E_0) - sum_{|k|>1} [G - G0](|Q-k|, Z - k^2),  G0 = 1/(w + E_0 - p^2).
         Tutto vive su w <= 0 e Z <= 1 (sotto gli spettri): funzioni reali, niente eta.  T(Q) = Gamma^-1(Q, 1).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

INV8PI = 1.0 / (8.0 * np.pi)


# ----------------------------------------------------------------------------------------------- forme chiuse
def gamma0_inv(Q, Z, EB):
    """8 pi * Gamma0^-1(Q, Z): T-matrice con impurita' nuda, maggioritari fuori dal mare (Z sotto soglia)."""
    Q2 = np.asarray(Q, float) ** 2
    Z = np.asarray(Z, float)
    R = np.sqrt(np.maximum(4.0 - 4.0 * Z + (Q2 - Z) ** 2, 0.0))
    return np.log(2.0 * EB / (R + 2.0 - Z))


def z_threshold(Q):
    Q = np.asarray(Q, float)
    return np.where(Q < 2.0, 1.0 + (Q - 1.0) ** 2, 0.5 * Q ** 2)


def z_molecule(Q, EB):
    """Polo di Gamma0 (molecola nuda bloccata da Pauli), NaN se non esiste sotto soglia."""
    Q = np.asarray(Q, float)
    Z = (4.0 + Q ** 4 - 4.0 * (EB - 1.0) ** 2) / (4.0 * EB + 2.0 * Q ** 2)
    ok = (Z >= 2.0 - 2.0 * EB) & (Z < z_threshold(Q))
    return np.where(ok, Z, np.nan)


# ----------------------------------------------------------------------------------------------- parte A
def chevy_polaron(EB):
    """E_pol di Chevy/NSCT: E = sum_{|q|<1} Gamma0(q, E + q^2), radice sotto il bordo molecola-buca."""
    qs = np.linspace(0.0, 1.0, 4001)
    zm = z_molecule(qs, EB)
    edge_vals = zm - qs ** 2
    edge = np.nanmin(edge_vals) if np.any(np.isfinite(edge_vals)) else 0.0
    edge = min(edge, 0.0)
    q_edge = qs[np.nanargmin(edge_vals)] if np.any(np.isfinite(edge_vals)) else None

    def sigma(E):
        f = lambda q: q / (2.0 * np.pi) * (8.0 * np.pi) / gamma0_inv(q, E + q * q, EB)
        pts = [q_edge] if q_edge is not None and 0.0 < q_edge < 1.0 else None
        return quad(f, 0.0, 1.0, points=pts, limit=400, epsabs=1e-12, epsrel=1e-10)[0]

    lo = -10.0 * (EB + 1.0)
    hi = edge - 1e-10 * max(1.0, abs(edge))
    E = brentq(lambda e: e - sigma(e), lo, hi, xtol=1e-13, rtol=1e-12)
    return E, edge, q_edge


def part_a(xs, Qs):
    rows = []
    for EB in xs:
        E, edge, q_edge = chevy_polaron(EB)
        t_nsct = gamma0_inv(Qs, 1.0 + E, EB)
        t_msct = gamma0_inv(Qs, 1.0, EB)
        rows.append(dict(x=EB, g=0.5 * np.log(EB), E_pol=E, edge=edge, q_edge=q_edge,
                         nsct_max=float(t_nsct.max()), nsct_Qmax=float(Qs[t_nsct.argmax()]),
                         nsct_Q0=float(t_nsct[0]),
                         msct_max=float(t_msct.max()), msct_Qmax=float(Qs[t_msct.argmax()]),
                         msct_Q0=float(t_msct[0])))
    return rows


# ----------------------------------------------------------------------------------------------- parte B
def gl(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (b + a), 0.5 * (b - a) * w


def interp2(xg, yg, T, x, y):
    """Bilineare su griglie non uniformi crescenti (fuori dominio: valore di bordo)."""
    i = np.clip(np.searchsorted(xg, x) - 1, 0, xg.size - 2)
    j = np.clip(np.searchsorted(yg, y) - 1, 0, yg.size - 2)
    tx = np.clip((x - xg[i]) / (xg[i + 1] - xg[i]), 0.0, 1.0)
    ty = np.clip((y - yg[j]) / (yg[j + 1] - yg[j]), 0.0, 1.0)
    return ((1 - tx) * (1 - ty) * T[i, j] + tx * (1 - ty) * T[i + 1, j]
            + (1 - tx) * ty * T[i, j + 1] + tx * ty * T[i + 1, j + 1])


def _delta_pi_core(s, Q2, Z):
    kk, ww = np.meshgrid(s.k, s.phi, indexing="ij")
    wgt = (np.outer(s.wk * s.k, s.wphi)).ravel() / (2.0 * np.pi ** 2)
    kk, cph = kk.ravel(), np.cos(ww.ravel())
    out = np.empty(Q2.size)
    step = max(1, s.chunk // kk.size)
    for a in range(0, Q2.size, step):
        q2 = Q2[a:a + step, None]
        z = Z[a:a + step, None]
        p2 = np.maximum(q2 + kk[None, :] ** 2 - 2.0 * np.sqrt(q2) * kk[None, :] * cph[None, :], 0.0)
        w = z - kk[None, :] ** 2
        S = interp2(s.p2, s.w, s.S, p2, w)
        out[a:a + step] = (1.0 / (w + s.E0 - p2 - S) - 1.0 / (w + s.E0 - p2)) @ wgt
    # coda k > kmax: G - G0 ~ S/(2k^2 + c)^2 con S lento (1/ln) preso al bordo -> S/(8 pi (2 kmax^2 + c))
    St = interp2(s.p2, s.w, s.S, np.full(Q2.size, s.kmax ** 2), Z - s.kmax ** 2)
    c = Q2 - Z - s.E0 - 0.5 * St
    return out + St / (8.0 * np.pi * (2.0 * s.kmax ** 2 + c))


def _build_S_core(s, P2, W):
    qq, ph = np.meshgrid(s.q, s.qphi, indexing="ij")
    wgt = (np.outer(s.wq * s.q, s.wqphi)).ravel() / (2.0 * np.pi ** 2)
    qq, cph = qq.ravel(), np.cos(ph.ravel())
    out = np.empty(P2.size)
    step = max(1, s.chunk // qq.size)
    for a in range(0, P2.size, step):
        p2 = P2[a:a + step, None]
        w = W[a:a + step, None]
        Q2 = np.maximum(p2 + qq[None, :] ** 2 + 2.0 * np.sqrt(p2) * qq[None, :] * cph[None, :], 0.0)
        gi = interp2(s.Q2, s.Z, s.Ginv, Q2, w + qq[None, :] ** 2)
        out[a:a + step] = (1.0 / gi) @ wgt
    return out


class SCTImpurity:
    """Impurita' singola nella T-matrice autoconsistente (solo il minoritario vestito; maggioritario libero)."""

    def __init__(self, EB, *, wmin=-400.0, kmax=12.0, pmax=14.0, n_w=110, n_z=120, n_kt=40, n_kl=24,
                 n_phi=40, n_q=40, n_qphi=48, chunk=400_000):
        self.EB = float(EB)
        self.kmax = kmax
        self.chunk = chunk
        # griglie: p, Q in p^2 / Q^2 (pari), w e Z fitte vicino a 0 / 1
        p = np.unique(np.concatenate([np.linspace(0, 2, 61), np.linspace(2, 6, 31), np.geomspace(6, pmax, 14)]))
        Q = np.unique(np.concatenate([np.linspace(0, 2.2, 67), np.linspace(2.2, 6, 25),
                                      np.geomspace(6, pmax + 1.0, 14)]))
        self.p2 = p ** 2
        self.Q2 = Q ** 2
        self.w = np.unique(np.concatenate([[0.0], -np.geomspace(1e-4, -wmin, n_w - 1)]))
        self.Z = np.unique(np.concatenate([1.0 - np.geomspace(1e-4, 1.0 - wmin, n_z - 1), [1.0]]))
        # quadratura per delta-Pi: k = 1 + t^2 su [1, 2], poi log k su [2, kmax]; phi = pi v^2
        t, wt = gl(n_kt, 0.0, 1.0)
        k1, wk1 = 1.0 + t ** 2, 2.0 * t * wt
        u, wu = gl(n_kl, np.log(2.0), np.log(kmax))
        k2, wk2 = np.exp(u), np.exp(u) * wu
        self.k = np.concatenate([k1, k2])
        self.wk = np.concatenate([wk1, wk2])
        v, wv = gl(n_phi, 0.0, 1.0)
        self.phi = np.pi * v ** 2
        self.wphi = 2.0 * np.pi * v * wv
        # quadratura per S: q in [0,1] addensato a 1, phi in [0, pi]
        s, ws = gl(n_q, 0.0, 1.0)
        self.q = np.sin(0.5 * np.pi * s)
        self.wq = 0.5 * np.pi * np.cos(0.5 * np.pi * s) * ws
        self.qphi, self.wqphi = gl(n_qphi, 0.0, np.pi)
        self.S = None
        self.E0 = None
        self.Ginv = None
        self.pool = None
        self.nproc = 1

    # --- S -> G -> delta-Pi -> Gamma^-1 tabellata
    def _G(self, p2, w):
        S = interp2(self.p2, self.w, self.S, p2, w)
        return 1.0 / (w + self.E0 - p2 - S), 1.0 / (w + self.E0 - p2)

    def _par(self, fn, a, b):
        """fn(self, a, b) a blocchi, sul pool se c'e' (le tabelle viaggiano con self: sono piccole)."""
        if self.pool is None:
            return fn(self, a, b)
        n = max(1, -(-a.size // (4 * self.nproc)))
        parts = self.pool.starmap(fn, [(self, a[i:i + n], b[i:i + n]) for i in range(0, a.size, n)])
        return np.concatenate(parts)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["pool"] = None
        return d

    def delta_pi(self, Q2, Z):
        """sum_{|k|>1} [G - G0](|Q-k|, Z - k^2) per coppie (Q2, Z) piatte."""
        Q2 = np.asarray(Q2, float).ravel()
        Z = np.asarray(Z, float).ravel()
        return self._par(_delta_pi_core, Q2, Z)

    def build_gamma(self):
        QQ, ZZ = np.meshgrid(self.Q2, self.Z, indexing="ij")
        g0 = gamma0_inv(np.sqrt(QQ), ZZ + self.E0, self.EB) * INV8PI
        dpi = self.delta_pi(QQ, ZZ).reshape(QQ.shape) if self.S is not None else 0.0
        self.Ginv = g0 - dpi

    def build_S(self):
        """S(p,w) = sum_{|q|<1} Gamma(|p+q|, w + q^2)."""
        pp, ww = np.meshgrid(self.p2, self.w, indexing="ij")
        return self._par(_build_S_core, pp.ravel(), ww.ravel()).reshape(pp.shape)

    def solve(self, *, E0_start, S_start=None, alpha=0.6, tol=1e-7, itmax=80, anderson=0, log=print):
        self.E0 = float(E0_start)
        self.S = S_start
        if self.S is None:                      # passo NSCT: Gamma con impurita' nuda
            self.build_gamma()
            self.S = self.build_S()
            self.E0 = float(self.S[0, -1])        # p = 0, w = 0 (ultimo nodo: griglia w crescente)
        hist = []
        X, F = [], []                           # Anderson: a x grande la mappa ha un modo oscillante (autovalore
        self.build_gamma()                      # < -4.7 a x = 5): la mixing semplice cade in un 2-ciclo
        if np.any(self.Ginv >= 0.0):
            bad = np.argwhere(self.Ginv >= 0.0)
            log(f"    it 0: Gamma^-1 >= 0 in {bad.shape[0]} celle (Q2,Z)=({self.Q2[bad[0,0]]:.3f},"
                f"{self.Z[bad[0,1]]:.4f}): oltre Thouless o molecola sotto mu -> stop")
            return False, hist
        for it in range(1, itmax + 1):
            S_new = self.build_S()
            f = (S_new - self.S).ravel()
            dS = float(np.max(np.abs(f)))
            if hist and dS > 3.0 * hist[-1][2]:
                X, F = [], []                   # passo di Anderson cattivo: storia azzerata
            X.append(self.S.ravel().copy())
            F.append(f)
            X, F = X[-(anderson + 1):], F[-(anderson + 1):]
            step = alpha * f
            if anderson and len(F) > 1:
                dF = np.diff(np.array(F), axis=0).T
                dX = np.diff(np.array(X), axis=0).T
                gam = np.linalg.lstsq(dF, f, rcond=1e-10)[0]
                step = step - (dX + alpha * dF) @ gam
            # a ridosso di Thouless (|Gamma^-1| ~ 1e-2) un passo pieno puo' attraversare lo zero di Gamma^-1:
            # si accorcia il passo (e si azzera la storia) finche' Gamma^-1 < 0 ovunque
            S_old, E_old = self.S, self.E0
            for bt in range(10):
                self.S = S_old + step.reshape(S_old.shape)
                self.E0 = float(self.S[0, -1])    # p = 0, w = 0 (ultimo nodo: griglia w crescente)
                self.build_gamma()
                if not np.any(self.Ginv >= 0.0):
                    break
                step = 0.5 * step
                X, F = X[-1:], F[-1:]
            else:
                self.S, self.E0 = S_old, E_old
                log(f"    it {it}: Gamma^-1 >= 0 anche col passo / 2^10 -> stop")
                return False, hist
            hist.append((it, self.E0, dS))
            if it <= 3 or it % 5 == 0 or dS < tol or bt:
                log(f"    it {it}: E0 {self.E0:+.6f}  max|dS| {dS:.2e}" + (f"  (passo / 2^{bt})" if bt else ""))
            if dS < tol:
                return True, hist
        return False, hist

    def thouless(self, Qs, *, refine=True):
        """8 pi Gamma^-1(Q, Z=1) con quadratura propria (non tabellata)."""
        Qs = np.asarray(Qs, float)
        g0 = gamma0_inv(Qs, 1.0 + self.E0, self.EB) * INV8PI
        dpi = self.delta_pi(Qs ** 2, np.ones_like(Qs))
        return 8.0 * np.pi * (g0 - dpi)

    def qp(self):
        """Z e m/m* del polarone dal tavolo di S (derivate a p=0, w=0)."""
        Sw = (self.S[0, -1] - self.S[0, -2]) / (self.w[-1] - self.w[-2])
        Sp = (self.S[1, -1] - self.S[0, -1]) / (self.p2[1] - self.p2[0])
        Zqp = 1.0 / (1.0 - Sw)
        return Zqp, Zqp * (1.0 + Sp)


def part_b(x_list, out_dir, *, grid=None, pool=None, nproc=1, tag="", start=None, alpha=0.6, tol=1e-7,
           itmax=80, hmax=0.3, anderson=0, start_grid=None, log=print):
    """Catena calda in x crescente (la partenza fredda dalla NSCT sovrastima Z e finisce oltre Thouless).

    Passo adattivo in ln x: a S fissata il termine nudo di 8 pi Gamma^-1 sale di 1 per unita' di ln x, quindi
    h <= 0.6 |max_Q 8 pi Gamma^-1| (e <= 0.3); se un passo fallisce si dimezza e si riparte dall'ultimo stato."""
    grid = grid or {}
    res = []
    if start is not None:
        S_prev, E_prev, x_prev, T_prev = start[:4]
        older = start[4] if len(start) > 4 else None      # (S, E0, x) precedente: predittore lineare in ln x
    else:
        S_prev = E_prev = x_prev = T_prev = older = None
    Qs = np.concatenate([np.linspace(0, 1.6, 33), [2.0, 2.5]])
    for target in x_list:
        hcap = hmax
        while x_prev is None or x_prev < target * (1.0 - 1e-9):
            if x_prev is None:
                EB = target
            else:
                h = min(np.log(target / x_prev), hcap, 0.6 * abs(T_prev) if older is None else 1.0)
                if h < 2e-3:
                    log(f"  passo {h:.1e} in ln x: a ridosso di Thouless (max {T_prev:+.4f} a x = {x_prev:.4g}), fine")
                    return res
                EB = x_prev * np.exp(h)
            t0 = time.time()
            solver = SCTImpurity(EB, **grid)
            solver.pool, solver.nproc = pool, nproc
            E_pol, _, _ = chevy_polaron(EB)
            if S_prev is not None and S_prev.shape != (solver.p2.size, solver.w.size):
                # stato da un'altra griglia (es. kmax/wmin piu' larghi): interpolato, fuori dominio al bordo
                g_old = start_grid if start_grid is not None else (lambda d: (d.p2, d.w))(SCTImpurity(1.0))
                pp, ww = np.meshgrid(solver.p2, solver.w, indexing="ij")
                S_prev = interp2(g_old[0], g_old[1], S_prev, pp, ww)
                if older is not None:
                    older = (interp2(g_old[0], g_old[1], older[0], pp, ww),) + tuple(older[1:])
                log(f"    stato di partenza interpolato sulla griglia nuova {S_prev.shape}")
            log(f"  x = E_B/E_F = {EB:.4g} (g = {0.5*np.log(EB):+.4f}), E_pol Chevy {E_pol:+.5f}")
            S_try, E_try = S_prev, E_prev
            if older is not None and S_prev is not None:
                f = np.log(EB / x_prev) / np.log(x_prev / older[2])
                S_try, E_try = S_prev + f * (S_prev - older[0]), E_prev + f * (E_prev - older[1])
            ok, hist = solver.solve(E0_start=E_try if S_prev is not None else E_pol, S_start=S_try, alpha=alpha,
                                   tol=tol, itmax=itmax, anderson=anderson, log=log)
            if not ok:
                if x_prev is None:
                    log("    -> partenza fredda fallita: serve un x piu' debole")
                    return res
                hcap = 0.5 * min(hcap, np.log(EB / x_prev))
                log(f"    -> fallito dopo {len(hist)} iterazioni: passo dimezzato a {hcap:.3g}")
                continue
            T = solver.thouless(Qs)
            Zqp, mm = solver.qp()
            r = dict(x=EB, g=0.5 * np.log(EB), ok=True, E0=solver.E0, E_pol_chevy=E_pol, Z=Zqp, m_over_mstar=mm,
                     T_Q0=float(T[0]), T_max=float(T.max()), Q_Tmax=float(Qs[T.argmax()]),
                     T=[float(v) for v in T], Q=[float(v) for v in Qs], iters=len(hist), sec=time.time() - t0)
            log(f"    -> ok True  E0 {solver.E0:+.5f} (Chevy {E_pol:+.5f})  Z {Zqp:.3f} m/m* {mm:.3f}  "
                f"8pi Gamma^-1(Q,1): Q=0 {T[0]:+.4f}, max {T.max():+.4f} a Q={Qs[T.argmax()]:.2f}  "
                f"({len(hist)} it, {r['sec']:.0f} s)")
            res.append(r)
            if S_prev is not None:
                older = (S_prev, E_prev, x_prev)
            S_prev, E_prev, x_prev, T_prev = solver.S.copy(), solver.E0, EB, float(T.max())
            hcap = min(hmax, 2.0 * hcap)
            np.savez(os.path.join(out_dir, f"sct_state{tag}_x{EB:.6g}.npz"), S=solver.S, E0=solver.E0, x=EB,
                     p2=solver.p2, w=solver.w,
                     T_max=T_prev)
            with open(os.path.join(out_dir, f"sct_scan{tag}.json"), "w") as fh:
                json.dump(res, fh, indent=1)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["a", "b", "ab"], default="a")
    ap.add_argument("--out", default="out/integration_audit/impurity_limit")
    ap.add_argument("--x", default="", help="E_B/E_F per la parte B, separati da ':'")
    ap.add_argument("--fine", action="store_true", help="parte B con griglie e quadrature x1.5")
    ap.add_argument("--workers", type=int, default=1, help="parte B: processi per le tabelle di ogni iterazione")
    ap.add_argument("--start", default="", help="parte B: stato .npz da cui partire (catena calda)")
    ap.add_argument("--start2", default="", help="parte B: stato precedente a --start (predittore lineare in ln x)")
    ap.add_argument("--hmax", type=float, default=0.3, help="parte B: passo massimo in ln x")
    ap.add_argument("--tag", default="", help="suffisso dei file della parte B")
    ap.add_argument("--alpha", type=float, default=0.6, help="parte B: mixing di S (modo oscillante a x grande: 0.3-0.4)")
    ap.add_argument("--tol", type=float, default=1e-7, help="parte B: max|dS| di arresto")
    ap.add_argument("--itmax", type=int, default=80)
    ap.add_argument("--anderson", type=int, default=0, help="parte B: storia della mixing di Anderson (0 = semplice)")
    ap.add_argument("--kmax", type=float, default=12.0, help="parte B: taglio in k della bolla (coda analitica oltre)")
    ap.add_argument("--wmin", type=float, default=-400.0, help="parte B: w minimo delle tabelle")
    ap.add_argument("--pmax", type=float, default=14.0, help="parte B: p massimo della tabella di S")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if "a" in args.part:
        xs = np.geomspace(0.05, 300.0, 61)
        Qs = np.linspace(0.0, 2.5, 1001)
        rows = part_a(xs, Qs)
        with open(os.path.join(args.out, "nsct_msct.json"), "w") as fh:
            json.dump(rows, fh, indent=1)
        print(" x=E_B/E_F    g      E_pol     bordo    | NSCT max_Q 8piG^-1 (Q*) | MSCT max (Q*)  Q=0")
        for r in rows[::4]:
            print(f" {r['x']:9.4g} {r['g']:+.3f} {r['E_pol']:+9.4f} {r['edge']:+9.4f} | {r['nsct_max']:+8.4f} "
                  f"({r['nsct_Qmax']:.2f}) | {r['msct_max']:+8.4f} ({r['msct_Qmax']:.2f}) {r['msct_Q0']:+8.4f}")
        crit = [r for r in rows if r["nsct_max"] >= 0.0]
        print("NSCT: Thouless raggiunto per", "nessun x" if not crit else f"x >= {crit[0]['x']:.4g}")
        cm = next((r for r in rows if r["msct_max"] >= 0.0), None)
        print("MSCT: primo x con Thouless", cm and f"{cm['x']:.4g} (Q* = {cm['msct_Qmax']:.2f})")
    if "b" in args.part:
        xl = [float(v) for v in args.x.split(":")] if args.x else [1.0, 2.0, 4.0, 8.0]
        grid = dict(kmax=args.kmax, wmin=args.wmin, pmax=args.pmax)
        if args.fine:
            grid.update(n_w=160, n_z=170, n_kt=60, n_kl=36, n_phi=60, n_q=60, n_qphi=72)
        start = None
        start_grid = None
        if args.start:
            st = np.load(args.start)
            if "p2" in st:
                start_grid = (st["p2"], st["w"])
            start = (st["S"], float(st["E0"]), float(st["x"]), float(st["T_max"]) if "T_max" in st else -0.3)
            if args.start2:
                s2 = np.load(args.start2)
                start = start + ((s2["S"], float(s2["E0"]), float(s2["x"])),)
        if args.workers > 1:
            from multiprocessing import Pool
            with Pool(args.workers) as pool:
                part_b(xl, args.out, grid=grid, pool=pool, nproc=args.workers, tag=args.tag, start=start,
                       alpha=args.alpha, tol=args.tol, itmax=args.itmax, hmax=args.hmax,
                       anderson=args.anderson, start_grid=start_grid)
        else:
            part_b(xl, args.out, grid=grid, tag=args.tag, start=start, alpha=args.alpha, tol=args.tol,
                   itmax=args.itmax, hmax=args.hmax,
                       anderson=args.anderson, start_grid=start_grid)

if __name__ == "__main__":
    main()
