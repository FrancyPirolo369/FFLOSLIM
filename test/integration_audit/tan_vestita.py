#!/usr/bin/env python3
"""Occupazione a k grande dalle coppie con le G VESTITE (11 nov 2026): primo ordine nel pezzo delle coppie occupate (Tan), tutti gli
ordini nella parte dinamica della D del minoritario (il pezzo dal mare di Fermi del maggioritario, enorme ad alta P).

Al primo ordine nel pezzo delle coppie (Q < QC, partner particella):
  minoritario   n_dn(k) = -int dO/2pi int d2Q/(2pi)^2 Gamma(Q, iO) < G_dn(k, iO - E_up(|Q-k|))^2 >_theta
  maggioritario n_up(k) =  int dO/2pi int d2Q/(2pi)^2 Gamma(Q, iO) < G_dn'(|Q-k|, iO - E_up(k)) >_theta      (G' = dG/dz)
con E_up(p) = p^2 - kF_up^2 + D0_up(p) (maggioritario quasi libero) e G_dn(p, z) = 1 / (z - (p^2 - kF_dn^2) - D_dn(p, z)) valutata nel
semipiano SINISTRO (Re z = -E_up < 0).  Con D_dn statica (= D0) si ritrova la formula di tan_c.py; ad alta P la D_dn dinamica a frequenza
negativa allarga il denominatore e la coda statica del minoritario e' troppo pesante (Luttinger dn 1.2-1.5 a .95-.97 con tan_c).
D_dn nel semipiano sinistro dai dati di Matsubara con l'integrale di Poisson (stabile: liscia, non serve la parte singolare):
  D(p, x + iy) = D_inf + (1/pi) int dw (-x) / (x^2 + (y - w)^2) [D(p, iw) - D_inf],   x < 0,   D(p, -iw) = conj D(p, iw)
(oltre l'ultima w della griglia: Re D congelata, Im D ~ 1/w).  Il pezzo delle coppie in D_dn (polo a -E_up) entra solo riflesso, ~C/k^2.
Densita': n(k) dalla G dello stato fino a k_c, oltre da qui.  VESTITA=0: D_dn statica (controllo: deve dare tan_c).
Uso (da X_FFLO_SLIM): python3 test/integration_audit/tan_vestita.py M0.97poliKL [...]   (griglia come tan_c.py)"""
import os, sys
for k_, v_ in (("KR", "32"), ("NKT", "44"), ("WT_MAX", "2000"), ("NWT", "70"), ("QMAX", "60"), ("NQH", "20"), ("NQL", "12"),
               ("OMG_MAX", "600"), ("NOMG", "32"), ("WMAX", "2e5"), ("NW", "280"), ("NWD", "186"), ("DPI_W", "500"), ("DPI_WMIN", "1e-9"),
               ("WIN_MIN", "0"), ("POLI_PASSO_O", "1"), ("POLI_NQR_ALTE", "24"), ("NUQMAX", "1e7"), ("NU", "115"), ("OMP_NUM_THREADS", "1")):
    os.environ.setdefault(k_, v_)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
import mini_sct as m, sct_radiale as sr, sct_poli as sp

R = os.environ.get("TAN_R", "out/report_20261103/mini_sct")
OUT = os.environ.get("TAN_OUT", "out/report_20261110")
QC = float(os.environ.get("TAN_QC", "12.0"))
VESTITA = os.environ.get("VESTITA", "1") == "1"
KC = [2.0, 3.0, 4.0, 6.0]
KG = np.unique(np.concatenate((np.linspace(1.5, 6.0, 10), np.geomspace(6.0, 48.0, 14))))
KT = [3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
os.makedirs(OUT, exist_ok=True)


def gamma_inv(tag, P, tu, td, su, sd):
    """Gamma^-1 sulla maglia come in sct_poli.passo (tabella della bolla in cache, stessa di tan_c.py)"""
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    q = np.unique(m.righe_q(mu, md))
    f = f"{OUT}/tab_{tag}{os.environ.get('TAB_SUF', '')}.npz"
    st_ = f"{R}/{tag}.npz"
    fresca = os.path.exists(f) and os.path.getmtime(f) > os.path.getmtime(st_)          # tabella piu' recente dello stato
    if fresca and np.load(f)["tab"].shape == (q.size, m.OMG.size):
        tab = np.load(f)["tab"]
    else:
        t0 = time.time()
        tab = sp.tabella_pi(q, m.OMG, su, sd)
        np.savez(f, tab=tab)
        print(f"  bolla {q.size}x{m.OMG.size} in {time.time() - t0:.0f} s", flush=True)
    qm = m.maglia_q(mu, md, q)
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    qff = ku - kd
    win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
    ref = float(p0[np.flatnonzero(win)[int(np.argmax(p0[win]))]])
    sh = float(tu["d"][-1, sr.NKT].real + td["d"][-1, sr.NKT].real)
    amin, oc = float(os.environ.get("A0_MIN", "1.0")), float(os.environ.get("G_OC", "1.0"))
    ginv = np.empty((qm.size, m.OMG.size), dtype=complex)
    for j in range(m.OMG.size):
        O = float(m.OMG[j])
        rq = np.log(np.maximum(q * q / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
        rm = np.log(np.maximum(qm * qm / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
        y = tab[:, j] + rq
        ginv[:, j] = PchipInterpolator(q, y.real)(qm) + 1j * PchipInterpolator(q, y.imag)(qm) - rm
    ginv[:, 0] = ginv[:, 0].real + 1e-14j
    ginv = ginv - ref - m.DELTA
    om_ = np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))
    a0 = np.maximum(qm * qm / 2 - (mu + md) + sh, amin)
    sp._P.update(qm=qm, ginv=ginv, lx=np.log(om_), om_=om_, a0=a0, jc=int(np.searchsorted(om_, oc)),
                 h=ginv + np.log(a0[:, None] - 1j * om_[None, :]) / (8 * np.pi))
    return qm


class Sinistra:
    """D_dn(p, x + iy), x < 0, dall'integrale di Poisson dei dati sull'asse immaginario (o statica se VESTITA=0).
    Quadratura con w = y + |x| tan(theta): il nucleo di Poisson diventa dtheta/pi e la lorentziana di larghezza |x| e' risolta per
    ogni (x, y) (una griglia fissa in w non la risolve a |x| piccolo o a |y| grande: prima versione sbagliata, 11 nov)."""

    def __init__(self, sd):
        self.sd = sd
        self.W = float(sp.WT[-1])
        xg, wg = np.polynomial.legendre.leggauss(int(os.environ.get("TAN_NPOI", "128")))
        self.tt = np.tan(0.5 * np.pi * xg)
        self.wt = 0.5 * wg                                                       # (1/pi) int dtheta su (-pi/2, pi/2)

    def Dw(self, w, p):
        """D(p, iw) (w con segno), oltre W: Re congelata, Im ~ 1/w"""
        D = self.sd.D(w, p)
        aw = np.abs(w)
        oltre = aw > self.W
        if oltre.any():
            D[oltre] = D[oltre].real + 1j * D[oltre].imag * (self.W / aw[oltre])[:, None]
        return D

    def reale(self, p, x):
        """D(p_i, x_j) e dD/dz(p_i, x_j) sull'asse reale negativo (y = 0): (Np, Nx) ciascuna.
        dD/dz = d/dx del Poisson = (1/(pi |x|)) int dtheta cos(2 theta) [D(i |x| tan theta) - D_inf] (niente differenze finite)"""
        p = np.atleast_1d(p)
        if not VESTITA:
            d0 = self.sd.d0(np.clip(p, self.sd.kt[0], self.sd.kt[-1]))
            return np.repeat(d0[:, None], x.size, axis=1).astype(complex), np.zeros((p.size, x.size), dtype=complex)
        Dinf = self.sd.D(np.array([self.W]), p)[0].real
        c2 = np.cos(2 * np.arctan(self.tt))                                        # cos(2 theta)
        Dv, dDv = np.empty((p.size, x.size), dtype=complex), np.empty((p.size, x.size), dtype=complex)
        for ix, xv in enumerate(x):
            F = self.Dw(abs(xv) * self.tt, p) - Dinf[None, :]                       # (Nth, Np)
            Dv[:, ix] = F.T @ self.wt + Dinf
            dDv[:, ix] = (F.T @ (self.wt * c2)) / abs(xv)
        return Dv, dDv

    def tabella(self, p, x, y):
        """D(p_i, x_j + i y_l) per p (Np,), x (Nx,), y (Ny,): (Np, Nx, Ny)"""
        p = np.atleast_1d(p)
        if not VESTITA:
            d0 = self.sd.d0(np.clip(p, self.sd.kt[0], self.sd.kt[-1]))
            return np.broadcast_to(d0[:, None, None], (p.size, x.size, y.size)).astype(complex)
        Dinf = self.sd.D(np.array([self.W]), p)[0].real                          # (Np,)
        out = np.empty((p.size, x.size, y.size), dtype=complex)
        for ix, xv in enumerate(x):
            w = (y[:, None] + abs(xv) * self.tt[None, :]).ravel()                 # (Ny * Nth,)
            Dv = self.Dw(w, p).reshape(y.size, self.tt.size, p.size)
            out[:, ix, :] = (np.tensordot(Dv - Dinf[None, None, :], self.wt, axes=([1], [0]))).T + Dinf[:, None]
        return out


def n_vestita(qm, su, sd, ks):
    """(len(ks), 2): n_up, n_dn dalle coppie con G_dn vestita nel semipiano sinistro"""
    ku, kd = su.kf, sd.kf
    E_up = lambda p: p * p - ku ** 2 + su.d0(np.clip(p, su.kt[0], su.kt[-1]))
    sel = qm <= QC
    ql = qm[sel]
    Qm, dQ = 0.5 * (ql[:-1] + ql[1:]), np.diff(ql)
    fq = Qm / (2 * np.pi)
    xg, wg = np.polynomial.legendre.leggauss(int(os.environ.get("TAN_NTH", "64")))
    th, wth = 0.5 * np.pi * (xg + 1), 0.5 * wg
    e = np.geomspace(1e-12, 1e8, int(os.environ.get("TAN_NE", "300")))

    def celle(g):
        g0, g1 = g[:, :-1], g[:, 1:]
        r = g1 / g0
        with np.errstate(all="ignore"):
            v = np.log(r) / (g1 - g0)
        return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (g0 + g1), v) * dQ[None, :]

    pan = [(s, e, celle(sp._gi_vec(s * e)[:, sel]) * fq[None, :]) for s in (-1.0, 1.0)]   # (NO, Nc) per pannello
    Y = np.concatenate([s * e for s, _, _ in pan])                                        # tutte le Omega dei pannelli
    S = Sinistra(sd)
    out = np.zeros((len(ks), 2))
    for i, k in enumerate(ks):
        p = np.sqrt(np.maximum(Qm[:, None] ** 2 + k * k - 2 * Qm[:, None] * k * np.cos(th)[None, :], 0.0))   # (Nc, Nth)
        # --- minoritario: G_dn(k, iO - E_up(p))^2, partner up particella (E_up(p) > 0)
        Eu = E_up(p)
        part = Eu > 1e-3
        xg_ = -np.geomspace(max(float(Eu[part].min()), 1e-3), float(Eu[part].max()), 160)[::-1]     # x < 0, crescente
        Dx = S.reale(np.array([k]), xg_)[0][0].real                                       # D(k, x) sull'asse reale negativo (Nx,)
        xi = k * k - kd ** 2
        Dq = np.interp(np.where(part, -Eu, xg_[-1]), xg_, Dx)                             # (Nc, Nth): D a x = -E_up(p)
        A = Eu + xi + Dq                                                                  # G = 1/(iO - A): analitica esatta in Omega
        tot = 0.0
        for s, ee, C in pan:
            O = s * ee
            K = np.empty((ee.size, Qm.size), dtype=complex)
            for c0 in range(0, ee.size, 50):
                c1 = min(ee.size, c0 + 50)
                G = 1.0 / (1j * O[c0:c1, None, None] - A[None])
                K[c0:c1] = np.where(part[None], G * G, 0.0) @ wth
            tot += sp.simpson(np.sum(C * K, axis=1) * ee, x=np.log(ee))
        out[i, 1] = float((-tot / (2 * np.pi)).real)
        # --- maggioritario: G_dn'(p, iO - E_up(k)), partner dn a p = |Q - k| (particella)
        a = float(E_up(k))
        if a <= 0:
            out[i, 0] = np.nan
            continue
        pg = np.unique(np.concatenate((np.linspace(0.0, max(k + QC, 1.0), 400)[1:], [kd])))
        Dr, dDr = S.reale(pg, np.array([-a]))
        Dr, dDr = Dr[:, 0].real, dDr[:, 0].real                                           # (Np,)
        Ap = np.interp(p, pg, a + pg * pg - kd ** 2 + Dr)                                  # G = 1/(iO - A), A = a + eps_dn(p) + D
        fac = np.interp(p, pg, 1.0 - dDr)                                                 # dG/dz = -G^2 (1 - dD/dz)
        pp = (p > kd)
        tot = 0.0
        for s, ee, C in pan:
            O = s * ee
            K = np.empty((ee.size, Qm.size), dtype=complex)
            for c0 in range(0, ee.size, 50):
                c1 = min(ee.size, c0 + 50)
                G = 1.0 / (1j * O[c0:c1, None, None] - Ap[None])
                K[c0:c1] = np.where(pp[None], -G * G * fac[None], 0.0) @ wth
            tot += sp.simpson(np.sum(C * K, axis=1) * ee, x=np.log(ee))
        out[i, 0] = float((tot / (2 * np.pi)).real)
    return out


def main():
    righe = []
    for tag in sys.argv[1:]:
        P = float(tag[1:5])
        ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
        z = np.load(f"{R}/{tag}.npz")
        tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
        td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
        su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
        sp._P.update(su=su, sd=sd)
        qm = gamma_inv(tag, P, tu, td, su, sd)
        a0 = lambda k: float(su.d0(min(k, su.kt[-1])) + sd.d0(min(k, sd.kt[-1])) - (ku ** 2 + kd ** 2))
        t0 = time.time()
        nv = n_vestita(qm, su, sd, KG)
        dens = {"up": sp.densita(su, kmax=tu["k"][-1]), "dn": sp.densita(sd, kmax=td["k"][-1])}
        f_ = lambda k: (k * k + a0(k) / 2) ** 2
        righe.append(f"{tag:12s} {'VESTITA' if VESTITA else 'statica'}  (Q < {QC}, {time.time() - t0:.0f} s)")
        righe.append("    k:              " + " ".join(f"{k:7.1f}" for k in KT))
        Rv = {s: np.array([np.exp(np.interp(np.log(k), np.log(KG), np.log(np.maximum(nv[:, j], 1e-300)))) * f_(k) for k in KT])
              for j, s in ((0, "up"), (1, "dn"))}
        Rg = {s: np.interp(KT, dens[s][1], dens[s][2]) * np.array([f_(k) for k in KT]) for s in ("up", "dn")}
        righe.append("    R coppie up:    " + " ".join(f"{x:7.3f}" for x in Rv["up"]))
        righe.append("    R coppie dn:    " + " ".join(f"{x:7.3f}" for x in Rv["dn"]))
        righe.append("    R da G   up:    " + " ".join(f"{x:7.3f}" for x in Rg["up"]))
        righe.append("    R da G   dn:    " + " ".join(f"{x:7.3f}" for x in Rg["dn"]))
        lg = np.log(KG)
        for j, (s, kf) in enumerate((("up", ku), ("dn", kd))):
            _, k, nk = dens[s]
            nl = kf ** 2 / (4 * np.pi)
            ng = np.maximum(nv[:, j], 1e-300)
            v, salto = [], []
            for kc in KC:
                mm = k < kc
                dentro = np.trapezoid(np.append(k[mm] * nk[mm], kc * np.interp(kc, k, nk)), np.append(k[mm], kc)) / (2 * np.pi)
                kk = np.unique(np.concatenate(([kc], KG[KG > kc])))
                nn = np.exp(np.interp(np.log(kk), lg, np.log(ng)))
                coda = np.trapezoid(kk * nn, kk) / (2 * np.pi) + nn[-1] * f_(kk[-1]) / (4 * np.pi * (kk[-1] ** 2 + a0(kk[-1]) / 2))
                v.append((dentro + coda) / nl)
                salto.append(np.interp(kc, k, nk) / nn[0] - 1)
            righe.append(f"    n/lib {s} (G fino a k_c, coppie vestite oltre) k_c " + " ".join(f"{kc:g}" for kc in KC) + ": "
                         + " ".join(f"{x:.4f}" for x in v) + "   | n_G/n_coppie - 1 a k_c: " + " ".join(f"{x:+.3f}" for x in salto))
        print("\n".join(righe[-8:]), flush=True)
    f = f"{OUT}/tan_vestita_{'v' if VESTITA else 's'}_{sys.argv[1]}_{sys.argv[-1]}.txt"
    open(f, "w").write("\n".join(righe) + "\n")
    print(f"tabella {f}")


if __name__ == "__main__":
    main()
