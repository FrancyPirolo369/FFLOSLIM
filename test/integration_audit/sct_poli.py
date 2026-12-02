#!/usr/bin/env python3
"""Ciclo SCT in Matsubara a T = 0 con le parti di superficie di Fermi in forma chiusa (10 nov 2026).
Schema di Pini et al., PRB 107, 054505 (2023), App. A: si sottrae analiticamente la parte di quasiparticella di G e si integra
numericamente solo un resto liscio.  In 2D la sottrazione e' esatta in impulso (niente trasformate in r: alla precisione che
serve sul disco, 1e-6, la superficie di Fermi non si risolve su una griglia in r).

Unita' come sct_radiale: eps_k = k^2, mu_s = kF_s^2, G_s(k, iw) = 1 / (iw - (k^2 - kF^2) - D_s(k, iw)), D(k, -iw) = conj D(k, iw).

Stato LISCIO: D(k, iw) dai nodi (k, w) dello stato con spline cubiche in (k, ln w); la stessa funzione entra in Pi, nel resto e in
Sigma (in sct_radiale la bolla locale usava Fn, log-log, il resto e Sigma tab_w/itp, lineari a tratti: 6-14e-6 di differenza sulla
bolla, 8e-6 fra disco e Q_FF, e i nodi di _dpi non allineati agli spigoli valevano fino a 5e-5; banco 10 nov su M0.70w3).

Forme chiuse (verificate 10 nov):
  int d2k/(2pi)^2 1/((k^2 + A)((Q-k)^2 + B)) = I/(2pi),  I = h(w)/(2ab),  a = sqrt(A), b = sqrt(B), w = (A + B + Q^2)/(2ab),
     h(w) = arccosh(w)/sqrt(w^2 - 1) (analitica fuori da (-inf, -1]); = mini_sct.pi_riga per NTH -> inf.
  (1/2pi) int dtheta 1/(|Q-k|^2 - z) = 1/(E sqrt(1 - (2Qk/E)^2)),  E = Q^2 + k^2 - z  (errore relativo < 1e-13).
Propagatore a due poli (sottrazione di quasiparticella con la posizione del polo che dipende da w):
  G_p(x, iw) = Z/(Z c - x) + (1 - Z)/(c - L - x),  x = k^2 - kF^2,  c = iw - D(kF, iw),  Z = 1/(1 + lambda0),
  lambda0 = d Re D(k, 0)/dx a kF.  Stesso polo e stesso residuo di G a kF per w -> 0; somma dei residui 1 (UV come G).
  S = G - G_p e' liscio a kF.
Bolla:  Pi[G] = Pi[G_p] (forma chiusa, 4 coppie di poli) + int (S_up <G_p,dn> + <G_p,up> S_dn) (radiale 1D, angoli chiusi)
               + int S_up S_dn (2D, liscio)."""
import os

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline

import mini_sct as m
import sct_radiale as sr

NKT = sr.NKT
WT = m.WT
LW = np.log(WT)
L_PES = float(os.environ.get("L_PES", "4.0"))     # distanza del polo pesante (unita' di E_F)


def hbes(A, B, Q):
    """int_0^inf r J0(Qr) K0(sqrt(A) r) K0(sqrt(B) r) dr per A, B complessi fuori da (-inf, 0]; broadcast."""
    A, B = np.broadcast_arrays(np.asarray(A, complex), np.asarray(B, complex))
    a, b = np.sqrt(A), np.sqrt(B)
    ab = a * b
    w = (A + B + Q * Q) / (2 * ab)
    d = w - 1
    sw = np.sqrt(w + 1) * np.sqrt(w - 1)
    with np.errstate(all="ignore"):
        h = np.log(w + sw) / sw
    h = np.where(np.abs(d) < 1e-4, 1 - d / 3 + 2 * d * d / 15, h)
    return h / (2 * ab)


def ang1(Q, k, z):
    """(1/2pi) int_0^2pi dtheta 1/(Q^2 + k^2 - 2Qk cos(theta) - z), z fuori dall'asse reale positivo"""
    E = Q * Q + k * k - z
    return 1.0 / (E * np.sqrt(1 - (2 * Q * k / E) ** 2))


class Stato:
    """Una specie: D(k, iw) liscia dai nodi dello stato (dizionario di sct_radiale: k, d (NWT x Nk), d0 (Nk)), kF, due poli."""

    def __init__(self, t, kf, L=L_PES):
        self.t, self.kf, self.kt, self.L = t, kf, t["k"], L
        d = t["d"]
        self.sr_ = RectBivariateSpline(self.kt, LW, d.real.T, kx=3, ky=3, s=0)
        self.si_ = RectBivariateSpline(self.kt, LW, d.imag.T, kx=3, ky=3, s=0)
        self.d0 = CubicSpline(self.kt, t["d0"].real)
        x = self.kt ** 2 - kf ** 2
        sel = np.abs(self.kt - kf) < float(os.environ.get("LAM_DK", "3e-3"))
        self.lam0 = float(np.polyfit(x[sel], t["d0"][sel].real, 1)[0])
        self.Z = 1.0 / (1.0 + self.lam0)
        lw = LW
        self.dl_r = CubicSpline(lw, self.sr_(kf, lw)[0])
        self.dl_i = CubicSpline(lw, self.si_(kf, lw)[0])

    def D(self, w, k):
        """D(k, iw) liscia, w con segno: (w.size, k.size)"""
        aw = np.abs(w)
        lx = np.log(np.clip(aw, WT[0], WT[-1]))
        kk = np.clip(k, self.kt[0], self.kt[-1])
        K, X = np.broadcast_arrays(kk[None, :], lx[:, None])
        d = self.sr_.ev(K, X) + 1j * self.si_.ev(K, X)
        lo = aw < WT[0]
        if lo.any():
            f = (aw[lo] / WT[0])[:, None]
            d0 = self.d0(kk)[None, :]
            d[lo] = d0 + (d[lo] - d0) * f
        return np.where(w[:, None] < 0, np.conj(d), d)

    def Dl(self, w):
        aw = np.abs(w)
        lx = np.log(np.clip(aw, WT[0], WT[-1]))
        d = self.dl_r(lx) + 1j * self.dl_i(lx)
        d = np.where(aw < WT[0], d * aw / WT[0], d)          # d0(kF) = 0
        return np.where(w < 0, np.conj(d), d)

    def poli(self, w):
        """residui (2,) e poli in u = k^2 (2, w.size): G_p = sum_j -r_j / (u - z_j)"""
        c = 1j * w - self.Dl(w)
        return np.array([self.Z, 1 - self.Z]), np.stack((self.kf ** 2 + self.Z * c, self.kf ** 2 + c - self.L))

    def zl(self, w):
        return self.kf ** 2 + 1j * w - self.Dl(w)

    def G(self, w, k):
        return 1.0 / (1j * w[:, None] - (k * k - self.kf ** 2)[None, :] - self.D(w, k))

    def Gp(self, w, k):
        r, z = self.poli(w)
        u = (k * k)[None, :]
        return -r[0] / (u - z[0][:, None]) - r[1] / (u - z[1][:, None])

    def Gl(self, w, k):
        return -1.0 / ((k * k)[None, :] - self.zl(w)[:, None])

    def S(self, w, k):
        return self.G(w, k) - self.Gp(w, k)

    def angp(self, Q, k, w):
        """media angolare di G_p(|Q - k|, iw): (w.size, k.size)"""
        r, z = self.poli(w)
        return -r[0] * ang1(Q, k[None, :], z[0][:, None]) - r[1] * ang1(Q, k[None, :], z[1][:, None])


def bolla_poli(Q, O, su, sd, nodi, locale=False):
    """int dw/2pi int d2k/(2pi)^2 G_up G_dn sui nodi in w dati (lista di array), con G = G_p (due poli) o G_l (locale)."""
    tot = 0j
    for w in nodi:
        nu = O - w
        if locale:
            ra, za = np.array([1.0]), su.zl(w)[None, :]
            rb, zb = np.array([1.0]), sd.zl(nu)[None, :]
        else:
            ra, za = su.poli(w)
            rb, zb = sd.poli(nu)
        f = 0j
        for i in range(ra.size):
            for j in range(rb.size):
                f = f + ra[i] * rb[j] * hbes(-za[i], -zb[j], Q)
        tot += np.trapezoid(f, w)
    return tot / (4 * np.pi ** 2)


def nodi_k(c_list, n=None, kmin=None, extra=None):
    """nodi radiali per i trapezi: base lineare fino a 3 e logaritmica fino a 60 (16 nodi log davano 6e-5 di errore sistematico
    sul resto e 4e-4 alla forza bruta tipo _dpi, prova sintetica esatta 10 nov), piu' grappoli geometrici attorno a c_list"""
    g = np.geomspace(kmin or float(os.environ.get("POLI_KCMIN", "1e-11")), 0.5, n or int(os.environ.get("POLI_NKC", "240")))
    nb = int(os.environ.get("POLI_NBASE", "150"))
    base = np.concatenate((np.linspace(1e-4, 3.0, nb), np.geomspace(3.0, 80.0, nb // 2)))
    k = np.concatenate([base] + [np.concatenate((c - g, c + g, [c])) for c in c_list if c > 1e-6] + ([extra] if extra is not None else []))
    k = np.unique(k)
    return k[k > 0]


def nodi_ts(punti, kmax=80.0, h=None, T=3.1):
    """nodi e pesi tanh-sinh (doppia esponenziale) a pannelli fra 0, i punti dati (singolarita' note: kF proprio, |Q +- kF| del
    partner) e alcuni tagli fissi: le singolarita' tipo 1/sqrt e log agli estremi dei pannelli si integrano a precisione di macchina.
    Sostituisce i trapezi sui grappoli geometrici, il cui errore cambiava da riga Q a riga Q (rumore ~0.5e-6 sul resto, 11 nov)."""
    h = h or float(os.environ.get("POLI_TS_H", "0.04"))
    b = np.unique(np.concatenate(([0.0], [p for p in punti if 0 < p < kmax], [1.5, 3.0, 6.0, 12.0, 30.0, kmax])))
    t = np.arange(-T, T + 0.5 * h, h)
    u = 0.5 * np.pi * np.sinh(t)
    sig = 1.0 / (1.0 + np.exp(-2 * np.abs(u)))                 # sigma(2|u|)
    lo = np.exp(-2 * np.abs(u)) * sig                           # sigma(-2|u|) senza cancellazioni
    wt = h * 0.5 * np.pi * np.cosh(t) * 4 * np.exp(-2 * np.abs(u)) / (1 + np.exp(-2 * np.abs(u))) ** 2
    ks, ws = [], []
    for a, c in zip(b[:-1], b[1:]):
        L = c - a
        if L <= 0:
            continue
        k = np.where(t <= 0, a + L * lo, c - L * lo)
        ks.append(k)
        ws.append(0.5 * L * wt)
    k, w = np.concatenate(ks), np.concatenate(ws)
    ok = (k > 0) & (w > 0)
    return k[ok], w[ok]


def resto_lin(Q, O, su, sd, nodi):
    """int dw/2pi int k dk/2pi [S_up(k, iw) <G_p,dn>(Q, k, nu) + S_dn(k, i nu) <G_p,up>(Q, k, w)]"""
    k1, w1 = nodi_ts([su.kf, abs(Q - sd.kf), Q + sd.kf])
    k2, w2 = nodi_ts([sd.kf, abs(Q - su.kf), Q + su.kf])
    tot = 0j
    for w in nodi:
        nu = O - w
        f1 = (su.S(w, k1) * sd.angp(Q, k1, nu)) @ (w1 * k1)
        f2 = (sd.S(nu, k2) * su.angp(Q, k2, w)) @ (w2 * k2)
        tot += np.trapezoid(f1 + f2, w)
    return tot / (4 * np.pi ** 2)


def resto_ss(Q, O, su, sd, nodi, nth=None, nk=None):
    """int dw/2pi int d2k/(2pi)^2 S_up(k, iw) S_dn(Q - k, i nu): S e' liscio, quadratura 2D modesta (Gauss-Legendre)"""
    nth = nth or int(os.environ.get("POLI_NTH", "48"))
    nk = nk or int(os.environ.get("POLI_NKSS", "160"))
    xg, wg = np.polynomial.legendre.leggauss(nth)
    th = 0.5 * np.pi * (xg + 1)
    wth = 0.5 * np.pi * wg
    # radiale: Gauss-Legendre a pannelli, piu' fitti attorno ai due kF
    edges = np.unique(np.concatenate(([0.0], su.kf + np.array([-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3]),
                                      sd.kf + np.array([-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3]), [1.5, 3.0, 6.0, 12.0, 25.0, 60.0])))
    edges = edges[edges >= 0]
    npan = edges.size - 1
    xk, wk = np.polynomial.legendre.leggauss(max(4, nk // npan))
    k = np.concatenate([0.5 * (b - a) * (xk + 1) + a for a, b in zip(edges[:-1], edges[1:])])
    wkk = np.concatenate([0.5 * (b - a) * wk for a, b in zip(edges[:-1], edges[1:])])
    tot = 0j
    for w in nodi:
        nu = O - w
        su_k = su.S(w, k)                                                    # (Nw, Nk)
        f = np.zeros(w.size, dtype=complex)
        for t, wt_ in zip(th, wth):
            p = np.sqrt(np.maximum(k * k - 2 * k * Q * np.cos(t) + Q * Q, 0.0))
            f += wt_ * ((su_k * sd.S(nu, p)) @ (wkk * k))
        tot += np.trapezoid(f, w)
    return tot / (4 * np.pi ** 3)


def densita(st, mu0=-1.0, nw=600, wmax=1e10, kmax=60.0):
    """n = int d2k/(2pi)^2 n(k),  n(k) = (1/pi) int_0^inf dw Re[G(k, iw) - G_a(k, iw)]  (Pini A2-A3: G_a(k, tau = 0^-) = 0)
    G_a = 1/(iw - k^2 + mu0) - (kF^2 - mu0)/(iw - k^2 + mu0)^2 toglie la coda 1/(iw) e 1/(iw)^2: il resto va come D/w^2.
    Ritorna (n / n_libero, k, n(k)).  Oltre l'ultimo k dello stato D resta congelata (coda di Tan non riprodotta oltre ~kF + 8)."""
    k = nodi_k([st.kf], n=160, kmin=1e-9)
    k = k[(k < kmax) & (np.abs(k - st.kf) > 1e-12)]
    w = np.geomspace(1e-14, wmax, nw)
    G = st.G(w, k)
    a = 1j * w[:, None] - (k * k)[None, :] + mu0
    Ga = 1.0 / a - (st.kf ** 2 - mu0) / a ** 2
    nk = np.trapezoid((G - Ga).real, w, axis=0) / np.pi
    n = np.trapezoid(k * nk, k) / (2 * np.pi)
    return n / (st.kf ** 2 / (4 * np.pi)), k, nk


def coda_tan(su_, sd_, dens_up, dens_dn, kc=None):
    """n/lib delle due specie con la coda di Tan attaccata a k_c.  Per k grande la T-matrice da'
    n_s(k) -> C / (k^2 + a0/2)^2,  a0 = -(mu0_up + mu0_dn) = D0_up(k) + D0_dn(k) - (kF_up^2 + kF_dn^2)  (soglia della coppia a Q ~ 0
    coi potenziali chimici nudi: A_k = 2 k^2 + a0 in n_s(k) = -int Gamma / (iO - A_k)^2); per k^2 >> a0/2 e' C / k^4, stesso C per
    le due specie.  In Matsubara n(k) a k grande e' una cancellazione fra parte statica e dinamica di D (~1e-3 ciascuna a .75): errori
    ~1e-4 non analitici di Gamma^-1 ad alta Omega la falsano (gobbo comune alle due specie oltre k ~ 10 a .75, 11 nov).  Percio' n(k)
    si usa solo entro k_c, dove R(k) = n(k) (k^2 + a0/2)^2 deve essere piatto, e oltre si mette C / (4 pi (k_c^2 + a0/2)), C = R(k_c).
    dens_* = uscita di densita().  Ritorna k_c e {specie: (n/lib, C, R a k_c * (0.75, 1, 1.25))}."""
    kc = kc or float(os.environ.get("TAN_KC", "6"))
    kc = min(kc, 0.8 * min(su_.kt[-1], sd_.kt[-1]))
    a0 = lambda k: su_.d0(np.clip(k, su_.kt[0], su_.kt[-1])) + sd_.d0(np.clip(k, sd_.kt[0], sd_.kt[-1])) - (su_.kf ** 2 + sd_.kf ** 2)
    out = {}
    for nome, st, (_, k, nk) in (("up", su_, dens_up), ("dn", sd_, dens_dn)):
        nl = st.kf ** 2 / (4 * np.pi)
        s = k < kc
        kk = np.append(k[s], kc)
        nn = np.append(nk[s], np.interp(kc, k, nk))
        dentro = np.trapezoid(kk * nn, kk) / (2 * np.pi)
        x = kc * np.array([0.75, 1.0, 1.25])
        R = np.interp(x, k, nk) * (x * x + a0(x) / 2) ** 2
        coda = R[1] / (4 * np.pi * (kc * kc + a0(kc) / 2))
        out[nome] = ((dentro + coda) / nl, float(R[1]), R)
    return kc, out


def dpi_bruta(Q, O, su, sd, nodi, nth=160, nkc=200):
    """riferimento: int dw/2pi int d2k/(2pi)^2 [G_up G_dn - G_l,up G_l,dn], quadratura 2D fitta alla _dpi (stato liscio)"""
    th = [np.geomspace(1e-9, np.pi, nth), np.linspace(0, np.pi, nth)]
    if Q > su.kf - sd.kf:
        h = np.arccos(np.clip((su.kf ** 2 + Q * Q - sd.kf ** 2) / (2 * su.kf * Q), -1, 1))
        g = np.geomspace(1e-10, 0.5, nth)
        th += [np.abs(h - g), h + g, [h]]
    th = np.unique(np.concatenate(th))
    th = th[(th >= 0) & (th <= np.pi)]
    tot = 0j
    for w in nodi:
        nu = O - w
        f = np.empty((w.size, th.size), dtype=complex)
        for it, t in enumerate(th):
            c, s = np.cos(t), np.sin(t)
            lst = [su.kf]
            disc = sd.kf ** 2 - (Q * s) ** 2
            if disc > 0:
                lst += [r for r in (Q * c + np.sqrt(disc), Q * c - np.sqrt(disc)) if r > 1e-3]
            k = nodi_k(lst, n=nkc, kmin=1e-10)
            p = np.sqrt(np.maximum(k * k - 2 * k * Q * c + Q * Q, 0.0))
            dif = su.G(w, k) * sd.G(nu, p) - su.Gl(w, k) * sd.Gl(nu, p)
            f[:, it] = np.trapezoid(k[None, :] * dif, k, axis=1)
        tot += np.trapezoid(np.trapezoid(f, th, axis=1), w)
    return tot / (4 * np.pi ** 3)


# ======================================================================================================================
# Ciclo: stessa struttura di sct_radiale (righe Q, colonne OMG, maglia, pin, celle in Q per Sigma), integrali nuovi.
# ======================================================================================================================
import multiprocessing as _mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator

_P = {}
NUQ, LNU, NU = sr.NUQ, sr.LNU, sr.NU
NA_S = int(os.environ.get("POLI_NA", "40"))


def _pool():
    return ProcessPoolExecutor(m.WORKERS, mp_context=_mp.get_context("fork"))


def _colonna(O):
    return colonna(O, _P["q"], _P["su"], _P["sd"])


def _colonna_chiusa(O):
    return colonna(O, _P["q"], _P["su"], _P["sd"], solo="chiusa")


def _colonna_resto(a):
    O, i0, i1 = a
    return colonna(O, _P["q_r"][i0:i1], _P["su"], _P["sd"], solo="resto")


def righe_resto(mu, md, qmax):
    """righe Q dove si calcola il resto liscio (poi Pchip): rade, fitte attorno a Q_FF e kF_up + kF_dn"""
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff, qs = ku - kd, ku + kd
    # a Q piccolo il resto ha un gradino di ~0.2e-6 sotto 0.02 Q_FF e poi cresce come Q^2: con sole 3 righe sotto 0.4 Q_FF la spline
    # sbagliava di 2e-6 (0.70, 11 nov); ad alta P il pin sta proprio li'
    a = np.array([1e-3, 3e-3, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98,
                  0.995, 1.0, 1.005, 1.02, 1.05, 1.1, 1.2, 1.4, 1.7, 2.0, 2.2]) * qff
    b = qs * np.array([0.9, 0.97, 0.99, 1.0, 1.01, 1.03, 1.1])
    # fra 2.2 Q_FF e 0.9 (kF_up + kF_dn) nessun buco: a P bassa (Q_FF piccolo) il vuoto faceva oscillare la spline (1.5e-6 a 0.20)
    gap = np.linspace(2.2 * qff, 0.9 * qs, max(3, int((0.9 * qs - 2.2 * qff) / 0.06) + 2))[1:-1]
    c = np.geomspace(qs + 0.3, qmax, int(os.environ.get("POLI_NQR_ALTE", "8")))
    r = np.unique(np.concatenate((a, b, c, gap)))
    return r[r <= qmax]


def spline_a_tratti(x, Y, xn, tagli):
    """Y (Nx, Nc) complessa su x -> xn, spline cubiche separate fra i tagli (Q_FF e kF_up + kF_dn): il resto ha uno spigolo a
    Q_FF a P bassa (pendenza +380 -> -800 in 1e-6 per unita' di Q/Q_FF a 0.20, 11 nov) e una spline sola lo smussava di ~0.75e-6"""
    bordi = [x[0]] + [t for t in tagli if x[0] < t < x[-1]] + [x[-1]]
    out = np.empty((xn.size, Y.shape[1]), dtype=complex)
    for a, b in zip(bordi[:-1], bordi[1:]):
        sx = (x >= a - 1e-14) & (x <= b + 1e-14)
        sn = (xn >= a - 1e-14) & (xn <= b + 1e-14)
        if not sn.any():
            continue
        if sx.sum() < 4:
            for c in range(Y.shape[1]):
                out[sn, c] = np.interp(xn[sn], x[sx], Y[sx, c].real) + 1j * np.interp(xn[sn], x[sx], Y[sx, c].imag)
            continue
        out[sn] = CubicSpline(x[sx], Y[sx].real, axis=0)(xn[sn]) + 1j * CubicSpline(x[sx], Y[sx].imag, axis=0)(xn[sn])
    return out


def tabella_pi(q, OMG, su, sd):
    """Pi(q, OMG): parte chiusa su tutta la tabella, resto liscio su righe/colonne rade e spline (in Q a tratti, in ln O)"""
    q_r = np.unique(np.concatenate((righe_resto(su.kf ** 2, sd.kf ** 2, q[-1]), [q[0], q[-1]])))
    jr = np.unique(np.concatenate(([0], np.arange(1, OMG.size, int(os.environ.get("POLI_PASSO_O", "3"))), [OMG.size - 1])))
    _P.update(q=q, su=su, sd=sd, q_r=q_r)          # prima di creare il pool: i processi figli vedono _P al momento del fork
    nb = int(os.environ.get("POLI_BLOCCHI_R", "4"))
    blocchi = np.array_split(np.arange(q_r.size), nb)
    with _pool() as ex:
        fc = ex.map(_colonna_chiusa, [float(O) for O in OMG], chunksize=1)
        if os.environ.get("POLI_SENZA_RESTO", "0") == "1":
            return np.array(list(fc), dtype=complex).T
        fr = ex.map(_colonna_resto, [(float(OMG[j]), int(b[0]), int(b[-1]) + 1) for j in jr for b in blocchi], chunksize=1)
        tab = np.array(list(fc), dtype=complex).T
        pezzi = list(fr)
    rr = np.empty((q_r.size, jr.size), dtype=complex)
    i = 0
    for c in range(jr.size):
        for b in blocchi:
            rr[b[0]:b[-1] + 1, c] = pezzi[i]
            i += 1
    # in Q: Pchip su ogni colonna rada; in O: Pchip in ln O sulle colonne rade (colonna O = 0 a parte, esatta)
    rq = spline_a_tratti(q_r, rr, q, [su.kf - sd.kf, su.kf + sd.kf])
    res = np.empty((q.size, OMG.size), dtype=complex)
    res[:, 0] = rq[:, 0]
    lo = np.log(OMG[jr[1:]])
    for i in range(q.size):
        res[i, 1:] = PchipInterpolator(lo, rq[i, 1:].real)(np.log(OMG[1:])) + 1j * PchipInterpolator(lo, rq[i, 1:].imag)(np.log(OMG[1:]))
    return tab + res


def griglia_p(sp_, n=None):
    """griglia fitta in p per tabulare S (liscio): lineare fino a kF + KR + 2, poi logaritmica fino a 70, grappolo attorno a kF"""
    n = n or int(os.environ.get("POLI_NP", "4000"))
    kend = sp_.kt[-1] + 2
    p = np.concatenate((np.linspace(0.0, kend, n)[1:], np.geomspace(kend, 85.0, 140), nodi_k([sp_.kf], n=240, kmin=1e-13)))
    return np.unique(p[p > 0])


def interp_p(pf, T, x):
    """T (Nw, Np) tabulata su pf, interpolata linearmente in x (array qualsiasi): (Nw, *x.shape)"""
    i = np.clip(np.searchsorted(pf, x) - 1, 0, pf.size - 2)
    t = np.clip((x - pf[i]) / (pf[i + 1] - pf[i]), 0.0, 1.0)
    return T[:, i] * (1 - t) + T[:, i + 1] * t


def _tab_S(sp_):
    """S del partner su (NUQ, p)"""
    p = griglia_p(sp_)
    return p, sp_.S(NUQ, p)


def colonna(O, q, su, sd, nth=None, nk=None, solo=None):
    """Pi(Q, iO) per tutte le righe q: Pi[G_p] chiusa (nodi fino a WMAX) + resto lineare + resto S S (finestra di sct_radiale).
    S si tabula una volta per pannello in w su una griglia fitta in p e si interpola: niente spline 2D nei cicli.
    solo = "chiusa": solo la parte in forma chiusa; "resto": solo il resto liscio."""
    out = np.zeros(q.size, dtype=complex)
    nw_tutti, nw_fin = [x[0] for x in m.nodi_w(O)], sr._nodi_w(O)
    if solo != "resto":
        for i, Q in enumerate(q):
            # oltre la finestra di dPi (DPI_W) G = G_l, come in sct_radiale: a k^2 ~ w grande G_p non coincide con G_l e il resto li'
            # non e' calcolato (lo scarto sarebbe una costante ~0.09 a 0.70: cade in Gamma^-1 ma sposta g)
            out[i] = bolla_poli(float(Q), O, su, sd, nw_tutti, locale=True) + bolla_poli(float(Q), O, su, sd, nw_fin) \
                - bolla_poli(float(Q), O, su, sd, nw_fin, locale=True)
    if solo == "chiusa" or os.environ.get("POLI_SENZA_RESTO", "0") == "1":
        return out
    nth = nth or int(os.environ.get("POLI_NTH", "48"))
    nk = nk or int(os.environ.get("POLI_NKSS", "160"))
    xg, wg = np.polynomial.legendre.leggauss(nth)
    th = 0.5 * np.pi * (xg + 1)
    wth = 0.5 * np.pi * wg
    edges = np.unique(np.concatenate(([0.0], su.kf + np.array([-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3]),
                                      sd.kf + np.array([-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3]), [1.5, 3.0, 6.0, 12.0, 25.0, 60.0])))
    edges = edges[edges >= 0]
    xk, wk = np.polynomial.legendre.leggauss(max(4, nk // (edges.size - 1)))
    kg = np.concatenate([0.5 * (b - a) * (xk + 1) + a for a, b in zip(edges[:-1], edges[1:])])
    wkg = np.concatenate([0.5 * (b - a) * wk for a, b in zip(edges[:-1], edges[1:])]) * kg
    pu, pd = griglia_p(su), griglia_p(sd)
    for w in sr._nodi_w(O):
        nu = O - w
        Tu, Td = su.S(w, pu), sd.S(nu, pd)                        # (Nw, Np)
        Su_g = interp_p(pu, Tu, kg)                               # (Nw, Nk)
        for i, Q in enumerate(q):
            Q = float(Q)
            k1, w1 = nodi_ts([su.kf, abs(Q - sd.kf), Q + sd.kf])
            k2, w2 = nodi_ts([sd.kf, abs(Q - su.kf), Q + su.kf])
            f1 = (interp_p(pu, Tu, k1) * sd.angp(Q, k1, nu)) @ (w1 * k1)
            f2 = (interp_p(pd, Td, k2) * su.angp(Q, k2, w)) @ (w2 * k2)
            lin = np.trapezoid(f1 + f2, w) / (4 * np.pi ** 2)
            p = np.sqrt(np.maximum(kg[None, :] ** 2 - 2 * kg[None, :] * Q * np.cos(th)[:, None] + Q * Q, 0.0))   # (Nth, Nk)
            Sd_p = interp_p(pd, Td, p)                            # (Nw, Nth, Nk)
            fss = np.einsum("wtk,wk,t,k->w", Sd_p, Su_g, wth, wkg)
            out[i] += lin + np.trapezoid(fss, w) / (4 * np.pi ** 3)
    return out


def _sk_poli(a):
    """Sigma(k, 0) e Sigma(k, iw) per un k; partner = _P[spec]; come sr._sk ma A = <G_p> chiusa + <S> numerica"""
    k, spec = a
    pt = _P[spec]
    qm, ginv, lx, h = _P["qm"], _P["ginv"], _P["lx"], _P["h"]
    a0, jc, om_, ol = _P["a0"], _P["jc"], _P["om_"], float(m.OMG[-1])
    Qa, Qb = qm[:-1], qm[1:]
    Qm, dQ = 0.5 * (Qa + Qb), Qb - Qa
    fq = Qm / (2 * np.pi)
    # <S>(Q, k, nu) su NUQ: Gauss-Legendre in theta, S interpolata linearmente sulla griglia fitta in p
    ps, Stab = _P["S_" + spec]
    xg, wg = np.polynomial.legendre.leggauss(NA_S)
    th = 0.5 * np.pi * (xg + 1)
    pq = np.sqrt(np.maximum(Qm[:, None] ** 2 + k * k - 2 * Qm[:, None] * k * np.cos(th)[None, :], 0.0))      # (Nq, Nth)
    AS = np.empty((Qm.size, NU), dtype=complex)
    for j in range(NU):
        sre = np.interp(pq, ps, Stab[j].real)
        sim = np.interp(pq, ps, Stab[j].imag)
        AS[:, j] = ((sre + 1j * sim) @ wg) * 0.5                                                              # (1/pi) int_0^pi
    def cell(g):
        g0, g1 = g[:-1], g[1:]
        r = g1 / g0
        with np.errstate(all="ignore"):
            v = np.log(r) / (g1 - g0)
        return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (g0 + g1), v) * dQ

    a_ir = _P.get("a_ir")

    def gi(O):
        ao = abs(O)
        if a_ir is not None and ao < om_[1]:                         # G_IR=pot (23 nov): come in _gi_vec
            g = ginv[:, 0] + (ginv[:, 1] - ginv[:, 0]) * (ao / om_[1]) ** a_ir
        elif ao >= om_[jc]:
            if ao >= ol:
                hh = h[:, -1]
            else:
                x = np.log(ao)
                j = int(np.clip(np.searchsorted(lx, x) - 1, jc, lx.size - 2))
                t = min(max((x - lx[j]) / (lx[j + 1] - lx[j]), 0.0), 1.0)
                hh = (1 - t) * h[:, j] + t * h[:, j + 1]
            g = hh - np.log(a0 - 1j * ao) / (8 * np.pi)
        else:
            x = np.log(np.maximum(ao, om_[0]))
            j = int(np.clip(np.searchsorted(lx, x) - 1, 0, lx.size - 2))
            t = min(max((x - lx[j]) / (lx[j + 1] - lx[j]), 0.0), 1.0)
            g = (1 - t) * ginv[:, j] + t * ginv[:, j + 1]
        return np.conj(g) if O < 0 else g

    def ang(nu):
        an = max(abs(nu), NUQ[0])
        r, zz = pt.poli(np.array([an]))
        a_ = -r[0] * ang1(Qm, k, zz[0, 0]) - r[1] * ang1(Qm, k, zz[1, 0])
        x = np.log(max(an, NUQ[0]))
        j = int(np.clip(np.searchsorted(LNU, x) - 1, 0, NU - 2))
        t = min(max((x - LNU[j]) / (LNU[j + 1] - LNU[j]), 0.0), 1.0)
        a_ = a_ + (1 - t) * AS[:, j] + t * AS[:, j + 1]
        return np.conj(a_) if nu < 0 else a_

    def sig(w):
        e = np.geomspace(float(os.environ.get("SIG_EMIN", "1e-10")), float(os.environ.get("SIG_EMAX", "60")), int(os.environ.get("NSE", "70")))
        pan = [-e[::-1], (w + e) if w > 0 else e]
        if w > 0:
            mm = np.geomspace(1e-10, 0.5 * w, int(os.environ.get("NSM", "20")))
            pan.append(np.unique(np.concatenate((mm, w - mm))))
        tot = 0j
        for ns in pan:
            v = np.array([np.sum(fq * ang(O - w) * cell(gi(O))) for O in ns])
            tot += simpson(v, x=ns) if sr.SIMPSON else np.trapezoid(v, ns)
        return tot / (2 * np.pi)

    s0 = sig(0.0)
    return np.array([s0] + [sig(float(w)) for w in WT])


_SPL = {}


def _spline_gi():
    """spline cubiche in ln Omega di Gamma^-1 (sotto G_OC) e di h (sopra), costruite una volta per tabella (per processo)"""
    if _SPL.get("chiave") is not _P["ginv"]:
        lx, jc = _P["lx"], _P["jc"]
        _SPL.update(chiave=_P["ginv"], lo=CubicSpline(lx[:jc + 1], _P["ginv"][:, :jc + 1], axis=1),
                    hi=CubicSpline(lx[jc:], _P["h"][:, jc:], axis=1))
    return _SPL


def _gi_vec(Os):
    """Gamma^-1 sulla maglia per un array di O: (O.size, Nq).  Come gi() di _sk_poli (vuoto tolto e rimesso sopra G_OC).
    GI_CUBICA=1: spline cubica in ln Omega invece della lineare fra i nodi (fattore ~2 fra nodi: l'errore lineare rompe l'analiticita'
    di Gamma(iOmega) e il pezzo di Sigma_dn ~ n_up Gamma(k) entra in n_dn(k) a k grande, 11 nov)."""
    qm, ginv, lx, h = _P["qm"], _P["ginv"], _P["lx"], _P["h"]
    a0, jc, om_ = _P["a0"], _P["jc"], _P["om_"]
    ol = float(m.OMG[-1])
    ao = np.abs(Os)
    # oltre l'ultimo nodo (OMG_MAX): G_CODA=1/O (default dall'11 nov sera) usa la forma analitica; G_CODA=congelata = vecchio
    # h = h_inf + beta/(iO) (Re h costante, Im h ~ 1/O).  Congelare Im h lascia in Gamma un errore ~ i c sgn(O) che non decade:
    # int dO sgn(O)/(iO - A)^2 = 2i/A -> n(k) ~ 1/k^2, R(k) ~ k^2 (gobbo della coda di Tan, 11 nov)
    coda = os.environ.get("G_CODA", "1/O")
    oltre = ao >= ol
    if os.environ.get("GI_CUBICA", "0") == "1":
        S = _spline_gi()
        x = np.log(np.maximum(ao, om_[0]))
        alto = ao >= om_[jc]
        X = np.empty((Os.size, qm.size), dtype=complex)
        if (~alto).any():
            X[~alto] = S["lo"](np.clip(x[~alto], lx[0], lx[jc])).T
        if alto.any():
            X[alto] = S["hi"](np.minimum(x[alto], lx[-1])).T
        if coda == "1/O" and oltre.any():
            X[oltre] = h[:, -1].real[None, :] + 1j * h[:, -1].imag[None, :] * (ol / ao[oltre])[:, None]
        if alto.any():
            X[alto] = X[alto] - np.log(a0[None, :] - 1j * ao[alto][:, None]) / (8 * np.pi)
        _sotto_ir(X, ao)
        return np.where((Os < 0)[:, None], np.conj(X), X)
    x = np.log(np.maximum(ao, om_[0]))
    alto = ao >= om_[jc]
    j = np.where(alto, np.clip(np.searchsorted(lx, x) - 1, jc, lx.size - 2), np.clip(np.searchsorted(lx, x) - 1, 0, lx.size - 2))
    t = np.clip((x - lx[j]) / (lx[j + 1] - lx[j]), 0.0, 1.0)
    t = np.where(alto & oltre, 1.0, t)
    jj = np.where(alto & oltre, lx.size - 2, j)
    X = np.where(alto[:, None], (1 - t)[:, None] * h[:, jj].T + t[:, None] * h[:, jj + 1].T,
                 (1 - t)[:, None] * ginv[:, jj].T + t[:, None] * ginv[:, jj + 1].T)
    if coda == "1/O" and oltre.any():
        X[oltre] = h[:, -1].real[None, :] + 1j * h[:, -1].imag[None, :] * (ol / ao[oltre])[:, None]
    X = X - np.where(alto[:, None], np.log(a0[None, :] - 1j * ao[:, None]) / (8 * np.pi), 0.0)
    _sotto_ir(X, ao)
    return np.where((Os < 0)[:, None], np.conj(X), X)


def _sotto_ir(X, ao):
    """G_IR=pot (23 nov 2026, delta -> 0): sotto il primo nodo dinamico om_[1] Gamma^-1(Q, iO) = Gamma^-1(Q, 0) + [Gamma^-1(Q, iO_1) -
    Gamma^-1(Q, 0)] (O/O_1)^a(Q), a dai primi due nodi dinamici (passo()).  Di default (G_IR=statico) sotto om_[0] = 0.01 O_1 resta il
    valore statico congelato e fra om_[0] e O_1 la lineare in ln O: a delta 1e-6 pesa ~1e-9, a delta 0 Gamma^-1(Q*, 0) = 0 e il tratto
    diventa un artefatto che dipende dalla maglia in Q.  In place su X (O.size, Nq), prima del coniugio per O < 0."""
    a_ir = _P.get("a_ir")
    if a_ir is None:
        return
    om1 = _P["om_"][1]
    sotto = ao < om1
    if sotto.any():
        g0, g1 = _P["ginv"][:, 0], _P["ginv"][:, 1]
        X[sotto] = g0[None, :] + (g1 - g0)[None, :] * (ao[sotto][:, None] / om1) ** _P["a_ir"][None, :]


def _celle(g):
    """int_cella dQ / Gamma^-1 con Gamma^-1 lineare nella cella: g (N, Nq) -> (N, Nq - 1)"""
    dQ = np.diff(_P["qm"])
    g0, g1 = g[:, :-1], g[:, 1:]
    r = g1 / g0
    with np.errstate(all="ignore"):
        v = np.log(r) / (g1 - g0)
    return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (g0 + g1), v) * dQ[None, :]


def _prep_AS(spec, ks):
    """<S_partner>(Q, k, nu) su (k, NUQ, Q radi): S e' liscio, poi si interpola sulle celle"""
    ps, Stab = _P["S_" + spec]
    qm = _P["qm"]
    qc = np.unique(np.concatenate((np.linspace(qm[0], min(4.0, qm[-1]), int(os.environ.get("POLI_NQC_LIN", "400"))),
                                   np.geomspace(min(4.0, qm[-1]), qm[-1], int(os.environ.get("POLI_NQC_LOG", "120"))))))
    xg, wg = np.polynomial.legendre.leggauss(NA_S)
    cth = np.cos(0.5 * np.pi * (xg + 1))
    out = np.empty((ks.size, NU, qc.size), dtype=complex)
    for i, k in enumerate(ks):
        p = np.sqrt(np.maximum(qc[:, None] ** 2 + k * k - 2 * qc[:, None] * k * cth[None, :], 0.0))      # (Nqc, Nth)
        out[i] = interp_p(ps, Stab, p) @ wg * 0.5
    return qc, out


def _sig_w(a):
    """Sigma_s(k, iw) per TUTTI i k della specie a una w (jw = -1: w = 0).  Gamma^-1 sulle celle una volta per nodo O, poi solo
    la media angolare del partner per ogni k: <G_p> in forma chiusa (2 poli) + <S> interpolata (S liscio)."""
    spec, jw = a
    w = 0.0 if jw < 0 else float(WT[jw])
    pt = _P[spec]
    ks = _P["ks_" + spec]
    qc, AS = _P["AS_" + spec]
    qm = _P["qm"]
    Qm = 0.5 * (qm[:-1] + qm[1:])
    fq = Qm / (2 * np.pi)
    iq = np.clip(np.searchsorted(qc, Qm) - 1, 0, qc.size - 2)
    tq = ((Qm - qc[iq]) / (qc[iq + 1] - qc[iq]))[None, :]
    e = np.geomspace(float(os.environ.get("SIG_EMIN", "1e-10")), float(os.environ.get("SIG_EMAX", "60")), int(os.environ.get("NSE", "70")))
    # Pannelli Omega = ancora + segno * e, integrati in t = ln e (le griglie sono geometriche: Simpson in t e' quello giusto).
    # Con Simpson in Omega (SIG_LOG=0, come sct_radiale) le code ~1/Omega sbagliano del 50% a w ~ 1e3 e, con un numero pari di
    # punti, scipy tratta a parte l'ULTIMO intervallo: il pannello Omega < 0 lo ha vicino al picco di Gamma a Omega = 0, quello
    # Omega > 0 lontano -> Sigma(k, 0) prende una parte immaginaria spuria (-0.12 a P .75), quasi uguale a ogni k (11 nov).
    if w > 0:
        mm = np.geomspace(float(os.environ.get("SIG_EMIN", "1e-10")), 0.5 * w, int(os.environ.get("NSM", "20")))
        pan = [(0.0, -1.0, e), (w, 1.0, e), (0.0, 1.0, mm), (w, -1.0, mm)]
    else:
        pan = [(0.0, -1.0, e), (0.0, 1.0, e)]
    log_ = os.environ.get("SIG_LOG", "1") == "1"
    if not log_:                                                                # vecchia strada, solo per confronto
        pan = [(0.0, 1.0, -e[::-1]), (w, 1.0, e)] + ([(0.0, 1.0, np.unique(np.concatenate((mm, w - mm))))] if w > 0 else [])
    tot = np.zeros(ks.size, dtype=complex)
    for anc, sg, ee in pan:
        ns = anc + sg * ee
        C = _celle(_gi_vec(ns)) * fq[None, :]                                  # (Nn, Ncelle)
        nu = ns - w
        an = np.maximum(np.abs(nu), NUQ[0])
        r, zz = pt.poli(an)
        lx_ = np.log(an)
        jn = np.clip(np.searchsorted(LNU, lx_) - 1, 0, NU - 2)
        tn = np.clip((lx_ - LNU[jn]) / (LNU[jn + 1] - LNU[jn]), 0.0, 1.0)[:, None]
        neg = (nu < 0)[:, None]
        for i, k in enumerate(ks):
            A = -r[0] * ang1(Qm[None, :], k, zz[0][:, None]) - r[1] * ang1(Qm[None, :], k, zz[1][:, None])
            Ak = (1 - tn) * AS[i][jn] + tn * AS[i][jn + 1]                       # (Nn, Nqc)
            A = A + (1 - tq) * Ak[:, iq] + tq * Ak[:, iq + 1]
            A = np.where(neg, np.conj(A), A)
            v = np.sum(A * C, axis=1)
            if log_:
                tot[i] += simpson(v * ee, x=np.log(ee))
            else:
                tot[i] += simpson(v, x=ns) if sr.SIMPSON else np.trapezoid(v, ns)
    return tot / (2 * np.pi)


def passo(tu, td, P, pin):
    """un passo del ciclo: Gamma dallo stato d'ingresso (parte_gamma), poi Sigma per tutti i k (parte_sigma)"""
    info = parte_gamma(tu, td, P, pin)
    ou, od = parte_sigma(tu, td)
    info["tempi"] = (info["tempi"][0], 0.0, time.time() - info.pop("t1"))      # Sigma = da fine bolla (come prima: <S> compreso)
    return ou, od, info


def parte_gamma(tu, td, P, pin, tab=None):
    """bolla, Gamma^-1 sulla maglia in Q e tutto cio' che serve a Sigma (in _P); tab = tabella della bolla gia' calcolata (prove)"""
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    su, sd = Stato(tu, ku), Stato(td, kd)
    _P.update(su=su, sd=sd)
    q = np.unique(m.righe_q(mu, md))
    t0 = time.time()
    if tab is not None:
        pass
    elif os.environ.get("POLI_RESTO_PIENO", "0") == "1":      # resto su tutta la tabella (lento: solo per controllo)
        _P.update(q=q)
        with _pool() as ex:
            tab = np.array(list(ex.map(_colonna, [float(O) for O in m.OMG], chunksize=1)), dtype=complex).T
    else:
        tab = tabella_pi(q, m.OMG, su, sd)
    _P["tab"], _P["q_tab"] = tab, q
    t1 = time.time()
    print(f"    bolla {q.size}x{m.OMG.size} in {t1 - t0:.0f} s", flush=True)
    qm = m.maglia_q(mu, md, q)
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    pff = float(PchipInterpolator(q, tab[:, 0].real)(qff))
    win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
    imax = np.flatnonzero(win)[int(np.argmax(p0[win]))]
    npin = int(os.environ.get("QM_PIN_N", "0"))
    if npin > 0 and pin == "max":
        # QM_PIN_N (23 nov, delta -> 0): maglia geometrica attorno al massimo.  Pchip ha il massimo su una RIGA della bolla (monotona fra
        # righe, derivata nulla all'estremo): si centra li' (cosi' il massimo e' un nodo della maglia, prima poteva cadere fino a mezza
        # cella da un nodo, ~5e-8 sotto il vero massimo) e si infittisce da QM_PIN_MIN a QM_PIN_MAX (in unita' di Q_FF).  Serve quando la
        # larghezza del picco sqrt(Gamma^-1/c) scende sotto il passo della maglia (~5e-4 vicino al pin): delta < ~1e-7 o Omega piccole a delta 0.
        wr = (q > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (q < 2 * qff)
        qs_ = float(q[np.flatnonzero(wr)[int(np.argmax(tab[wr, 0].real))]])
        gq = np.geomspace(float(os.environ.get("QM_PIN_MIN", "1e-7")), float(os.environ.get("QM_PIN_MAX", "0.02")), npin) * qff
        qm = np.unique(np.concatenate((qm, [qs_], qs_ - gq, qs_ + gq)))
        qm = qm[(qm >= q[0]) & (qm <= q[-1])]
        p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
        win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
        imax = np.flatnonzero(win)[int(np.argmax(p0[win]))]
    ref = float(p0[imax]) if pin == "max" else pff
    ginv = np.empty((qm.size, m.OMG.size), dtype=complex)
    sh = float(tu["d"][-1, NKT].real + td["d"][-1, NKT].real)
    amin = float(os.environ.get("A0_MIN", "1.0"))
    oc = float(os.environ.get("G_OC", "1.0"))
    for j in range(m.OMG.size):
        O = float(m.OMG[j])
        rq = np.log(np.maximum(q * q / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
        rm = np.log(np.maximum(qm * qm / 2 - (mu + md) + sh, amin) - 1j * O) / (8 * np.pi) if O >= oc else 0.0
        y = tab[:, j] + rq
        ginv[:, j] = PchipInterpolator(q, y.real)(qm) + 1j * PchipInterpolator(q, y.imag)(qm) - rm
    ginv[:, 0] = ginv[:, 0].real + 1e-14j
    # riferimento libero (serve a g): spostato qui perche' con G_FISSO fissa il livello di Gamma^-1
    fr = 0.0
    for (w,) in m.nodi_w(0.0):
        fr += np.trapezoid(hbes(-(mu + 1j * w), -(md - 1j * w), qff), w)
    fr = float((fr / (4 * np.pi ** 2)).real)
    s0 = sr.chi_libero(P) if P <= 0.8 else fr - np.log(2 * m.WMAX) / (8 * np.pi)
    g_stato = sr.g_di(ref + m.DELTA - fr + s0)             # il g a cui QUESTO stato sarebbe critico (pin sul massimo)
    g_fisso = os.environ.get("G_FISSO")
    if g_fisso is not None:
        # ACCOPPIAMENTO FISSATO (13 nov), parametrizzato con la distanza dalla criticita'.
        # Gamma^-1 = Pi - max Pi - d con d > 0 SEMPRE (come la linea critica, ma con d al posto di delta), e d si aggiusta a ogni passo
        # in ln d finche' il g dello stato, g(d) = g_di(max Pi + d - fr + s0), arriva al g fissato.  A convergenza Gamma^-1 = Pi - livello(g):
        # e' esattamente la soluzione ad accoppiamento fissato, non un'approssimazione.
        # Perche' non fissare direttamente il livello: vicino alla linea max Pi cresce come ln(1/d) al calare di d (Sigma da coppie quasi
        # critiche), quindi l'iterazione su d = livello - max Pi ha guadagno ~ 1/d > 1 e scavalca lo zero (prova su Leonardo: P .41,
        # distanza +1.7e-4 al primo passo, -3.5e-2 al quinto, stato distrutto).  In ln d il passo e' limitato (fattore G_DPASSO) e d non
        # puo' diventare negativo: e' la variabile instabile tenuta in mano, come fa il pin sulla linea.
        gt = float(g_fisso)
        d_lib = -(gt + 0.5 * np.log(2.0)) / (4 * np.pi) + fr - s0 - float(p0[imax])     # d che darebbe g fissato su QUESTO Pi
        dmin, dmax = float(os.environ.get("G_DMIN", "1e-7")), float(os.environ.get("G_DMAX", "0.3"))
        fat = float(os.environ.get("G_DPASSO", "3.0"))
        d_prima = _P.get("d_gfisso")
        if d_prima is None:                                  # primo passo: d del livello se positivo, altrimenti il minimo
            distanza = float(np.clip(d_lib, dmin, dmax))
        else:                                               # passo successivo: verso d_lib, al piu' di un fattore fat in ln d
            bersaglio = max(d_lib, d_prima / fat)
            distanza = float(np.clip(np.exp(np.clip(np.log(bersaglio / d_prima), -np.log(fat), np.log(fat))) * d_prima, dmin, dmax))
        _P["d_gfisso"] = distanza
        g_stato = sr.g_di(float(p0[imax]) + distanza - fr + s0)
        ginv = ginv - float(p0[imax]) - distanza
    else:
        distanza = m.DELTA
        ginv = ginv - ref - m.DELTA
    om_ = np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))
    a0 = np.maximum(qm * qm / 2 - (mu + md) + sh, amin)
    _P.update(qm=qm, ginv=ginv, lx=np.log(om_), om_=om_, a0=a0, jc=int(np.searchsorted(om_, oc)),
              h=ginv + np.log(a0[:, None] - 1j * om_[None, :]) / (8 * np.pi), imax=int(imax))
    _P["a_ir"] = None
    if os.environ.get("G_IR", "statico") == "pot":
        # esponente della parte dinamica ai primi due nodi, per Q (vedi _sotto_ir); dal rapporto complesso: per una potenza pura
        # c O^a la fase e' costante e |rapporto| = (O_2/O_1)^a
        d1, d2 = ginv[:, 1] - ginv[:, 0], ginv[:, 2] - ginv[:, 0]
        with np.errstate(all="ignore"):
            a_ir = np.log(np.abs(d2) / np.abs(d1)) / np.log(m.OMG[2] / m.OMG[1])
        _P["a_ir"] = np.clip(np.where(np.isfinite(a_ir), a_ir, 1.0), 0.2, 2.0)
        print(f"    G_IR pot: esponente al pin {_P['a_ir'][imax]:.3f}, Gamma^-1(Q*, iO_1) {ginv[imax, 1]:.3e} (O_1 {m.OMG[1]:.1e}), "
              f"maglia {qm.size} Q", flush=True)
    _P["S_dn"], _P["S_up"] = _tab_S(sd), _tab_S(su)
    _P["dn"], _P["up"] = sd, su
    t2 = time.time()
    for s, t, spec in (("up", tu, "dn"), ("dn", td, "up")):
        _P["ks_" + spec] = np.asarray(t["k"], float)
        _P["AS_" + spec] = _prep_AS(spec, _P["ks_" + spec])
    print(f"    <S> per Sigma in {time.time() - t2:.0f} s", flush=True)
    info = dict(cupola=1e5 * (float(p0[imax]) - pff), xtop=float(qm[imax]) / qff, xs=qm / qff, p0=1e5 * (p0 - pff),
                tempi=(t1 - t0, 0.0, 0.0), lam=(su.lam0, sd.lam0), t1=t1)
    info["g"] = g_stato                                   # con G_FISSO: il g di questo passo, tende al g fissato
    info.update(g_stato=g_stato, distanza=distanza)
    return info


def parte_sigma(tu, td):
    """Sigma di entrambe le specie su tutti i k dello stato, con la Gamma in _P (parte_gamma)"""
    su, sd = _P["su"], _P["sd"]
    out = {}
    for s, t, spec in (("up", tu, "dn"), ("dn", td, "up")):
        t2 = time.time()
        if os.environ.get("POLI_SIGMA_K", "0") == "1":                # vecchia strada, parallela su k (lenta: solo per controllo)
            with _pool() as ex:
                ss = np.array(list(ex.map(_sk_poli, [(float(k), spec) for k in t["k"]], chunksize=1)))
        else:
            with _pool() as ex:
                ss = np.array(list(ex.map(_sig_w, [(spec, j) for j in range(-1, WT.size)], chunksize=1))).T   # (Nk, 1 + NWT)
        print(f"    Sigma {s}: {t['k'].size} k in {time.time() - t2:.0f} s", flush=True)
        s00 = ss[NKT, 0]
        o = dict(k=t["k"], d0=(ss[:, 0] - s00).real + 0j, d=(ss[:, 1:] - s00).T)
        o["taglio"] = float(np.mean(o["d"].imag > 0))
        o["taglio_kf"] = float(WT[o["d"][:, NKT].imag > 0].max()) if np.any(o["d"][:, NKT].imag > 0) else 0.0
        neg = o["d"].imag > 0                                                       # (NWT, Nk): W < 0
        vic = (np.abs(t["k"] - (su.kf if s == "up" else sd.kf)) < 0.1)[None, :]
        bassa = (WT < 1.0)[:, None]
        rel = np.where(neg, o["d"].imag / np.maximum(np.abs(o["d"]).max(axis=0, keepdims=True), 1e-300), 0.0)
        print(f"    W<0 {s}: vicino a kF w<1 {np.mean(neg[:, vic[0]][WT < 1]):.3f}, w>=1 {np.mean(neg[:, vic[0]][WT >= 1]):.3f}; "
              f"lontano w<1 {np.mean(neg[:, ~vic[0]][WT < 1]):.3f}, w>=1 {np.mean(neg[:, ~vic[0]][WT >= 1]):.3f}; "
              f"max |W<0|/max|D| per k {rel.max():.1e}", flush=True)
        if os.environ.get("POLI_TAGLIO", "1") == "1":
            o["d"] = o["d"].real + 1j * np.minimum(o["d"].imag, 0.0)
        out[s] = o
    return out["up"], out["dn"]


W_ZETA = (1e-6, 1e-4, 1e-2)


def zeta_massa(su, sd):
    """Residuo di quasiparticella e massa efficace a kF dallo stato, per specie.
    G = 1/(iw - x - D), x = k^2 - kF^2.  A kF: D(kF, iw) ~ -i w (1/Z - 1), quindi Z(w) = 1/(1 - Im D(kF, iw)/w): in un liquido di Fermi
    non dipende da w per w -> 0; vicino alla criticita' (smorzamento ~ |w|^(2/3)) scende con w, per questo si da' a tre w.
    Massa: energia di quasiparticella E = Z (1 + lambda0) x, lambda0 = d Re D(k, 0)/dx a kF, quindi m*/m = 1/(Z (1 + lambda0))."""
    pezzi = []
    for nome, st in (("up", su), ("dn", sd)):
        w = np.array(W_ZETA)
        Z = 1.0 / (1.0 - st.Dl(w).imag / w)
        pezzi.append(f"{nome} " + "/".join(f"{x:.4g}" for x in Z) + f" m* {1.0 / (Z[0] * (1.0 + st.lam0)):.4g}")
    s = "Z(w 1e-6,1e-4,1e-2) " + " ".join(pezzi)
    if os.environ.get("ZETA_IR"):
        # ZETA_IR="1e-10,1e-9,1e-8,1e-7" (23 nov, delta -> 0): Z e esponente locale di -Im D(kF, iw) a w piccole, pezzo a parte (il
        # formato di "Z(w 1e-6,1e-4,1e-2)" lo leggono altri script)
        w = np.array([float(x) for x in os.environ["ZETA_IR"].split(",")])
        pz = []
        for nome, st in (("up", su), ("dn", sd)):
            im = -st.Dl(w).imag
            im2 = -st.Dl(1.25 * w).imag
            with np.errstate(all="ignore"):
                al = np.log(im2 / im) / np.log(1.25)
            pz.append(f"{nome} Z " + "/".join(f"{1.0 / (1.0 + x / y):.4g}" for x, y in zip(im, w)) + " alpha " + "/".join(f"{a:.3f}" for a in al))
        s += f" | IR(w {os.environ['ZETA_IR']}) " + " ".join(pz)
    return s


def _estendi_ir(wt, d, d0):
    """nodi in w sotto il primo nodo salvato (WT_MIN abbassato, 23 nov): D(k, iw) = d0(k) + [D(k, iw_1) - d0(k)] (w/w_1)^a(k), a dai primi
    due nodi salvati.  Senza, sr.riporta terrebbe D(k, iw) = D(k, iw_1) costante sotto w_1 (Im D finita a w -> 0)."""
    nuovi = WT[WT < wt[0] * (1 - 1e-9)]
    if nuovi.size == 0:
        return wt, d
    r1, r2 = d[0] - d0, d[1] - d0                                      # (Nk,)
    with np.errstate(all="ignore"):
        a = np.log(np.abs(r2) / np.abs(r1)) / np.log(wt[1] / wt[0])
    a = np.clip(np.where(np.isfinite(a), a, 1.0), 0.3, 1.5)
    est = d0[None, :] + r1[None, :] * (nuovi[:, None] / wt[0]) ** a[None, :]
    print(f"    seme esteso a w piccole: {nuovi.size} nodi da {nuovi[0]:.0e}, esponente a(k) {a.min():.2f}..{a.max():.2f}", flush=True)
    return np.concatenate((nuovi, wt)), np.concatenate((est, d))


def carica_stato(z, ku, kd):
    """stato salvato (npz) sulle griglie correnti, esteso a potenza sotto il suo primo nodo in w se WT_MIN e' piu' basso"""
    out = []
    for kk, dd, d00, kf in (("ku", "du", "d0u", ku), ("kd", "dd", "d0d", kd)):
        wt, d = _estendi_ir(z["wt"], z[dd], z[d00])
        out.append(sr.riporta(wt, z[kk], d, z[d00], kf))
    return out


def main():
    sys.modules.setdefault("sct_poli", sys.modules[__name__])        # occupazione.py importa sct_poli: deve trovare QUESTO modulo (_P)
    P, pin, n, tag = float(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    os.makedirs(m.OUT, exist_ok=True)
    if sys.argv[5] == "lorentz":
        # 18 nov 2026: seme di Lorentziane a larghezza costante SEME_ETA (D = -i eta, parte reale nulla), niente storia: per gli stati
        # normali a distanza fissata (DELTA = d >> 1e-6 col pin sul massimo: a convergenza e' la soluzione normale al g che esce)
        eta = float(os.environ.get("SEME_ETA", "0.05"))
        tu = sr.locale(sr.griglia_k(ku), eta * np.ones(WT.size), 0 * WT)
        td = sr.locale(sr.griglia_k(kd), eta * np.ones(WT.size), 0 * WT)
        z = {}
        print(f"seme: Lorentziane di larghezza {eta:g}", flush=True)
    else:
        z = np.load(sys.argv[5])
        tu, td = carica_stato(z, ku, kd)
        print(f"ripresa da {sys.argv[5]}", flush=True)
    print(f"griglie IR: OMG_MIN {m.OMG[1]:.0e} (NOMG {m.OMG.size - 1}), WT_MIN {WT[0]:.0e} (NWT {WT.size}), "
          f"SIG_EMIN {os.environ.get('SIG_EMIN', '1e-10')}, DELTA {m.DELTA:g}, G_IR {os.environ.get('G_IR', 'statico')}, "
          f"QM_PIN_N {os.environ.get('QM_PIN_N', '0')}", flush=True)
    # accoppiamento fissato: si riprende la distanza dalla criticita' solo se la storia e' della stessa g (non da uno stato critico)
    if os.environ.get("G_FISSO") is not None and "d_gfisso" in getattr(z, "files", ()) and np.isfinite(z["d_gfisso"]) \
            and abs(float(z["g_fisso"]) - float(os.environ["G_FISSO"])) < 1e-9:
        _P["d_gfisso"] = float(z["d_gfisso"])
        print(f"    G_FISSO: distanza ripresa {_P['d_gfisso']:.3e}", flush=True)
    tol, tol_g = float(os.environ.get("STOP_TOL", "0")), float(os.environ.get("STOP_G", "0"))
    g_prima, aa = None, None
    if int(os.environ.get("AA_M", "0")) > 0:
        from anderson import Anderson
        aa = Anderson(int(os.environ["AA_M"]), sr.ALPHA)
    for it in range(1, n + 1):
        ou, od, info = passo(tu, td, P, pin)
        dentro, fuori = sr.d_of(P, tu, td), sr.d_of(P, ou, od)
        su_o, sd_o = Stato(ou, ku), Stato(od, kd)
        dn_u, dn_d = densita(su_o, kmax=ou["k"][-1]), densita(sd_o, kmax=od["k"][-1])
        nu_, nd_ = dn_u[0], dn_d[0]
        kc, tan = coda_tan(su_o, sd_o, dn_u, dn_d)
        riga = (f"[{tag} it{it}] cupola {info['cupola']:.1f}e-5 a {info['xtop']:.4f} Q_FF, D {dentro:.4f} -> {fuori:.4f}, g ciclo {info['g']:+.5f}"
                + (f" passo {info['g'] - g_prima:+.5f}" if g_prima is not None else "")
                + f" | tempi Pi {info['tempi'][0]:.0f} Sigma {info['tempi'][2]:.0f} s | lambda0 {info['lam'][0]:+.3f} {info['lam'][1]:+.3f}"
                + f" | n/lib (k <= kF+KR) up {nu_:.4f} dn {nd_:.4f} | W<0 up {ou['taglio']:.3f} dn {od['taglio']:.3f}"
                + f" | Tan k_c {kc:.2f}: n/lib up {tan['up'][0]:.4f} dn {tan['dn'][0]:.4f} C up {tan['up'][1]:.4g} dn {tan['dn'][1]:.4g}"
                + " R(0.75,1,1.25 k_c) up " + "/".join(f"{r:.4g}" for r in tan["up"][2]) + " dn " + "/".join(f"{r:.4g}" for r in tan["dn"][2]))
        if os.environ.get("OCC_FEDELE", "0") == "1":
            # occupazione fedele fino a OCC_KMAX (occupazione.py): G esterne = stato d'uscita, partner = stato d'ingresso (quello che
            # entra in questa Sigma), Gamma = quella di questo passo (_P): e' la parte a tau < 0 della Sigma appena calcolata
            try:
                import occupazione as oc
                riga += oc.riga_log(oc.densita_fedele(su_o, sd_o, _P["su"], _P["sd"], paralleli=True))
            except Exception as e:                      # il conto dell'occupazione non deve mai fermare il ciclo
                riga += f" | fedele: errore {type(e).__name__}: {e}"
        riga += " | " + zeta_massa(su_o, sd_o) + f" | distanza {info['distanza']:.3e} g stato {info['g_stato']:+.5f}"
        # STOP_IR (23 nov, delta -> 0): D di STOP_TOL e' a w ~ 4e-3 (0.40) e non vede le w piccole; con STOP_IR > 0 serve anche
        # |Im D_out - Im D_in| < STOP_IR |Im D_in| a kF, per entrambe le specie, a ogni w di STOP_IR_W (lista con virgole)
        ir_ok = True
        tol_ir = float(os.environ.get("STOP_IR", "0"))
        if tol_ir > 0:
            wir = np.log([float(x) for x in os.environ.get("STOP_IR_W", "1e-8").split(",")])
            imkf = lambda t: np.interp(wir, LW, -t["d"][:, NKT].imag)
            rel = max(float(np.max(np.abs(imkf(o) - imkf(t)) / np.maximum(np.abs(imkf(t)), 1e-300))) for t, o in ((tu, ou), (td, od)))
            ir_ok = rel < tol_ir
            riga += f" | IR rel {rel:.2e}"
        print(riga, flush=True)
        g_fermo = tol_g <= 0 or (g_prima is not None and abs(info["g"] - g_prima) < tol_g)
        g_prima = info["g"]
        if aa is None:
            for t, o in ((tu, ou), (td, od)):
                t["d"] = (1 - sr.ALPHA) * t["d"] + sr.ALPHA * o["d"]
                t["d0"] = (1 - sr.ALPHA) * t["d0"] + sr.ALPHA * o["d0"]
        else:
            vec = lambda a, b: np.concatenate([np.concatenate((v.real.ravel(), v.imag.ravel())) for v in (a["d"], a["d0"], b["d"], b["d0"])])
            nuovo = aa.passo(vec(tu, td), vec(ou, od))
            i = 0
            for t in (tu, td):
                for key in ("d", "d0"):
                    n_ = t[key].size
                    v = nuovo[i:i + n_].reshape(t[key].shape) + 1j * nuovo[i + n_:i + 2 * n_].reshape(t[key].shape)
                    t[key] = v.real + 1j * np.minimum(v.imag, 0.0) if key == "d" else v
                    i += 2 * n_
        np.savez(f"{m.OUT}/{tag}.npz", wt=WT, ku=tu["k"], kd=td["k"], du=tu["d"], dd=td["d"], d0u=tu["d0"], d0d=td["d0"],
                 xs=info["xs"], p0=info["p0"], cupola=info["cupola"], xtop=info["xtop"], k=it,
                 d_gfisso=_P.get("d_gfisso", np.nan), g_fisso=float(os.environ.get("G_FISSO", "nan")))
        g_arrivato = os.environ.get("G_FISSO") is None or abs(info["g"] - float(os.environ["G_FISSO"])) < float(os.environ.get("G_TOL", "2e-4"))
        if tol > 0 and abs(fuori - dentro) < tol * dentro and g_fermo and g_arrivato and ir_ok:
            print(f"    convergenza: |D uscita - D ingresso| < {tol} D a it{it}", flush=True)
            break


if __name__ == "__main__":
    main()
