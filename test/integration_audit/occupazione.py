#!/usr/bin/env python3
"""Occupazione n(k) fedele a k grande dalla G e dalla Gamma del ciclo sct_poli (12 nov 2026).

In SCT n_s(k) = G_s(k, tau = 0^-).  Lontano da kF l'occupazione viene SOLO dalla parte di Sigma a tau < 0 (coppie occupate; il mare
di Fermi del partner, D_dn ~ 145 a P .97, veste la G ma non la popola).  Al primo ordine in quella parte (errore relativo ~ n(k)):
    n_s(k) = int d2Q/(2pi)^2 int dO/2pi Gamma(Q, iO) K_s(k, Q, iO),
    K_s(k, Q, iO) = int_0^inf ds e^{iOs} g2_s(k, s) < g_sb(|Q - k|, s) >_theta ,
    g_s(p, s) = G_s(p, tau = s > 0),   g2_s(k, s) = int_0^s g_s(k, s - u) g_s(k, u) du      (dalla G dello stato, senza approssimazioni).
Con g = -e^{-E s} (G statica) e' la formula delle coppie di tan_c (verificato a 3e-4 / 4e-6).

PROBLEMA 1 (12 nov): la cancellazione in Omega.  K e' analitica a Re z < 0, quindi in esatto conta solo la parte di Gamma a energia
NEGATIVA (coppie buca-buca); quella a energia positiva, enorme (decade come 1/ln Omega) deve annullarsi nell'integrale in Omega.  A k
grande la cancellazione chiede Gamma a ~1e-6 relativo per ogni Q < QC e Omega fino a ~10 (2k^2 + a0): impossibile.  Sintomi a P .97:
R(k) dipendeva da QC, dalla griglia in Omega e saliva a 3.3.
CURA 1 (12 nov): sottrazione esatta della parte a energia positiva (alla Pini: si toglie in forma analitica cio' che da' zero).
La bolla e' chi = chi_> + chi_<, con la parte buca-buca
    chi_<(Q, tau < 0) = int d2p/(2pi)^2 G_up(|Q - p|, tau) G_dn(p, tau)          (prodotto delle parti di BUCA delle due G).
Gamma_> = 1 / (Gamma^-1 - chi_<) ha singolarita' solo a energia positiva (sull'asse reale negativo Gamma_>^-1 e' reale, negativa e
crescente: nessuno zero), quindi int Gamma_> K = 0 esattamente e
    n_s(k) = int d2Q/(2pi)^2 int dO/2pi [Gamma - Gamma_>] K_s ,        Gamma - Gamma_> = - chi_< Gamma^2 / (1 - chi_< Gamma).
L'integrando e' proporzionale a chi_<: nessuna cancellazione, nessuna dipendenza da QC o dalla coda di Gamma ad alta Omega.
Allo stesso modo Sigma si scrive senza cancellazioni: Sigma_> = Gamma (x) G_<(partner), Sigma_< = [Gamma - Gamma_>] (x) G_>(partner)
(sigma_pulita; il termine Gamma_> (x) G_>, zero in esatto, nel ciclo vale ~ +320 e lascia il suo errore nelle parti di buca).

PROBLEMA 2 (12 nov): le buche dello stato.  chi_< si fa con le parti di buca delle G, e quelle dello stato del ciclo lontano da kF
sono sbagliate (a P .97 la buca del minoritario e' gonfiata del 27-47% a k < 3 e di fattori 3-16 oltre k = 16, e con la dipendenza dal
tempo sbagliata).  Con quelle buche il conto dava n/lib dn = 0.86 a P .97: Luttinger violato del 14%.
CURA 2 (12 nov): punto fisso del settore di buca (buche_autoconsistenti).  A settore di particella fermo (Gamma_>, parti di particella,
buche entro kF + dk, vedi _raccordo) si itera
    buche -> chi_< -> Gamma - Gamma_> -> Sigma_<(p, tau) -> buche:   h_s(p, t) = int du g2_s(p, u) Sigma_<(p, -(t + u))
tutto in tau, senza cancellazioni; 4-6 passate.  A P .97: n/lib dn 0.860 -> 0.996, up 1.002, R(16) = 2.03 per le due specie (Luttinger
nel limite molecolare chiede ~2.1), spostamento del massimo della bolla +4.9e-6 (g -6e-5).

Densita' (densita_fedele): n(k) di Dyson fino a kF + dk, buche al punto fisso fino a K_MAX, coda C/(k^2 + a0/2)^2 oltre.
Uso da solo (da X_FFLO_SLIM): python3 test/integration_audit/occupazione.py M0.97poliKL [...]  (env della griglia del run come tan_c;
tabella della bolla in cache out/report_20261110/tab_<tag><OCC_TAB_SUF>.npz).  Nel ciclo: sct_poli con OCC_FEDELE=1.
OCC_VECCHIA=1 tiene anche le celle della formula non sottratta (int Gamma K, n_fedele), per confronto."""
import os
import sys

for k_, v_ in (("KR", "32"), ("NKT", "44"), ("WT_MAX", "2000"), ("NWT", "70"), ("QMAX", "60"), ("NQH", "20"), ("NQL", "12"),
               ("OMG_MAX", "600"), ("NOMG", "32"), ("WMAX", "2e5"), ("NW", "280"), ("NWD", "186"), ("DPI_W", "500"), ("DPI_WMIN", "1e-9"),
               ("WIN_MIN", "0"), ("POLI_PASSO_O", "1"), ("POLI_NQR_ALTE", "24"), ("NUQMAX", "1e7"), ("NU", "115"), ("OMP_NUM_THREADS", "1")):
    os.environ.setdefault(k_, v_)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

import sct_poli as sp

QC = float(os.environ.get("OCC_QC", "12.0"))            # taglio in Q: chi_< oltre kF_up + kF_dn viene solo dalle code delle occupazioni
K_MAX = float(os.environ.get("OCC_KMAX", "24.0"))            # da qui la coda di Tan: R(k) sale ancora del 2% fra 16 e 32 (P .97)
NTH = int(os.environ.get("OCC_NTH", "96"))
P_CUT = float(os.environ.get("OCC_PCUT", "24.0"))       # impulso massimo della buca del minoritario in chi_<
HP, HF = float(os.environ.get("OCC_HP", "0.08")), float(os.environ.get("OCC_HF", "0.1"))    # passo tanh-sinh: radiale e angolare
S_NODI = np.concatenate(([0.0], np.geomspace(float(os.environ.get("OCC_SMIN", "1e-8")), float(os.environ.get("OCC_SMAX", "1e4")),
                                             int(os.environ.get("OCC_NS", "480")))))
W_NODI = np.geomspace(float(os.environ.get("OCC_WMIN", "1e-10")), float(os.environ.get("OCC_WMAXF", "1e7")), int(os.environ.get("OCC_NW", "1000")))
E_PAN = np.geomspace(1e-12, 1e8, int(os.environ.get("OCC_NE", "400")))     # nodi |Omega| dei pannelli di Gamma (come tan_c)
VECCHIA = os.environ.get("OCC_VECCHIA", "0") == "1"
GINV = None                                              # prove: funzione Os -> Gamma^-1 sulla maglia sp._P["qm"] al posto di sp._gi_vec
_O = {}


def _momenti(c, n=4):
    """m_j(c) = int_0^1 x^j e^{cx} dx, j < n, c immaginario puro: ricorrenza m_j = (e^c - j m_{j-1}) / c per |c| >= 1, serie sotto"""
    c = np.asarray(c, dtype=complex)
    out = np.empty((n,) + c.shape, dtype=complex)
    gr = np.abs(c) >= 1.0
    cs = np.where(gr, c, 1.0)
    ec = np.exp(cs)
    m = (ec - 1) / cs
    out[0] = m
    for j in range(1, n):
        m = (ec - j * m) / cs
        out[j] = m
    if (~gr).any():
        cc = c[~gr]
        f = 1.0
        ser = np.zeros((n,) + cc.shape, dtype=complex)
        for t in range(22):                                 # |c| < 1: errore < 1/22!
            if t > 0:
                f /= t
            ct = cc ** t * f
            for j in range(n):
                ser[j] += ct / (t + j + 1)
        out[:, ~gr] = ser
    return out


def filon_cubica(x, y):
    """pesi M (y.size, (x.size - 1) * 4): int_{x0}^{x_end} e^{i y x} f(x) dx = M @ c, con c i coefficienti della spline cubica di f
    (f = sum_n c[j, n] (x - x_j)^n sull'intervallo j, potenze crescenti; c appiattito con indice 4 j + n).  Filon esatta sull'interpolante:
    con l'interpolante lineare gli spigoli ai nodi danno oscillazioni ~ e^{i y x_j} / y^2 che una griglia logaritmica in y non campiona
    (scarto +-5e-3 su n(k) a k = 12, segno che cambiava raddoppiando i nodi; 12 nov); con la cubica restano ~ 1 / y^4."""
    h = np.diff(x)
    M = np.empty((y.size, h.size, 4), dtype=complex)
    for a in range(0, h.size, 128):
        b = min(a + 128, h.size)
        mo = _momenti(1j * np.outer(y, h[a:b]))              # (4, Ny, nb)
        e0 = np.exp(1j * np.outer(y, x[a:b])) * h[a:b][None, :]
        for n in range(4):
            M[:, a:b, n] = e0 * mo[n] * h[a:b][None, :] ** n
    return M.reshape(y.size, -1)


def _coef(x, F):
    """coefficienti della spline cubica di F (Nx, N) lungo x, nell'ordine di filon_cubica: ((Nx - 1) * 4, N)"""
    c = CubicSpline(x, F, axis=0).c[::-1]                    # (4, Nx - 1, N), potenze crescenti
    return np.ascontiguousarray(c.transpose(1, 0, 2)).reshape(-1, F.shape[1])


def pesi():
    """pesi delle due trasformate (una volta per processo): w -> s per G(iw), s -> |Omega| per K e chi_<"""
    if "M" not in _O:
        _O["M"] = filon_cubica(W_NODI, S_NODI)          # int_0^inf dw e^{+i w s} F(iw)
        _O["V"] = filon_cubica(S_NODI, E_PAN)           # int_0^inf ds e^{+i |O| s} K(s)
    return _O["M"], _O["V"]


def trasf_s(K):
    """K(s) (Ns, N) reale sui nodi S_NODI -> int_0^inf ds e^{+i|O|s} K(s) sui nodi E_PAN: (NE, N)"""
    return pesi()[1] @ _coef(S_NODI, K)


def g_tau(st, p, lato=1):
    """G(p, tau) della G dello stato sui nodi s = S_NODI >= 0: lato = +1 la parte di PARTICELLA, tau = +s; lato = -1 la parte di BUCA,
    tau = -s (a s = 0 e' l'occupazione di Dyson).  Riferimento 1/(iw - e), e = xi + D0(p), con trasformata analitica (toglie la coda
    1/(iw)); il resto F = G - ref decade come 1/w^2: spline cubica in w e Filon.  st.D e' la D dello stato come la usa il ciclo.
    Ritorna (S_NODI.size, p.size)."""
    M, _ = pesi()
    p = np.asarray(p, float)
    xi = p * p - st.kf ** 2
    e = xi + st.d0(np.clip(p, st.kt[0], st.kt[-1]))
    e = np.where(np.abs(e) < 1e-12, 1e-12, e)
    out = np.empty((S_NODI.size, p.size))
    s = S_NODI[:, None]
    for a in range(0, p.size, 128):
        b = min(a + 128, p.size)
        F = 1.0 / (1j * W_NODI[:, None] - xi[None, a:b] - st.D(W_NODI, p[a:b])) - 1.0 / (1j * W_NODI[:, None] - e[None, a:b])
        c = _coef(W_NODI, F)
        ea = np.abs(e[None, a:b])
        if lato > 0:                                     # (1/pi) Re int e^{-iws} F = (1/pi) Re [M @ conj(c)]
            an = np.where(e[None, a:b] > 0, -np.exp(-s * ea), 0.0)
            out[:, a:b] = an + (M @ np.conj(c)).real / np.pi
        else:                                            # (1/pi) Re int e^{+iws} F
            an = np.where(e[None, a:b] < 0, np.exp(-s * ea), 0.0)
            out[:, a:b] = an + (M @ c).real / np.pi
    return out


def conv_tau(g):
    """g2(s) = int_0^s g(s - u) g(u) du: la G^2 della sola parte di particella (nulla in s = 0, ~ s g(0+)^2).  La G^2 intera conterrebbe
    anche la parte di buca della linea esterna (secondo ordine) e darebbe K(0) != 0, cioe' una coda ~1/Omega da non integrare.
    g sui nodi S_NODI (g[0] = g(0+)); interpolazione cubica in ln s, Gauss-Legendre su [0, s/2] (simmetria u <-> s - u)."""
    ls = np.log(S_NODI[1:])
    sp_ = CubicSpline(ls, g[1:])

    def gi(u):
        u = np.asarray(u)
        piccolo = u < S_NODI[1]
        v = sp_(np.log(np.maximum(u, S_NODI[1])))
        return np.where(piccolo, g[0] + (g[1] - g[0]) * u / S_NODI[1], v)

    # u/s in [0, 1/2] a pannelli geometrici verso 0 (le parti veloci di g, ~1/E con E fino a ~1e3, stanno a u piccolo)
    xg, wg = np.polynomial.legendre.leggauss(int(os.environ.get("OCC_NCONV", "16")))
    bordi = 0.5 * np.concatenate(([0.0], np.geomspace(1e-7, 1.0, 8)))
    x = np.concatenate([a + 0.5 * (b - a) * (xg + 1) for a, b in zip(bordi[:-1], bordi[1:])])
    w = np.concatenate([0.5 * (b - a) * wg for a, b in zip(bordi[:-1], bordi[1:])])
    s = S_NODI[1:, None]
    u = s * x[None, :]
    out = np.zeros(S_NODI.size)
    out[1:] = 2 * np.sum(gi(s - u) * gi(u) * w[None, :], axis=1) * S_NODI[1:]
    return out


def griglia_p(st, pmax):
    """p fitta fino a pmax, con un grappolo attorno a kF (gradino Z delle parti di buca e di particella; a s grande cambiano in ~1/(v s))"""
    g = np.geomspace(1e-7, 0.5 * st.kf, 70)
    p = np.concatenate((np.linspace(0.0, pmax, int(os.environ.get("OCC_NP", "900"))), st.kf - g, st.kf + g))
    return np.unique(p[(p >= 0) & (p <= pmax)])


def _mappa(f, lavori, paralleli):
    """pool creato qui, cioe' DOPO che _O contiene cio' che serve ai figli (fork)"""
    if not paralleli:
        return [f(a) for a in lavori]
    with sp._pool() as ex:
        return list(ex.map(f, lavori, chunksize=1))


def _tab(a):
    nome, lato, i0, i1 = a
    return g_tau(_O["stati_p"][nome], _O["pg"][nome][i0:i1], lato)


def _pannelli_ts(bordi, h, T=3.1):
    """nodi e pesi tanh-sinh sui pannelli fra i bordi (ordinati): i gradini e le concentrazioni agli estremi vanno a precisione di macchina"""
    t = np.arange(-T, T + 0.5 * h, h)
    u = 0.5 * np.pi * np.sinh(t)
    ex = np.exp(-2 * np.abs(u))
    lo = ex / (1 + ex)
    wt = h * 0.5 * np.pi * np.cosh(t) * 4 * ex / (1 + ex) ** 2
    xs, ws = [], []
    for a, c in zip(bordi[:-1], bordi[1:]):
        L = c - a
        if L <= 1e-12:
            continue
        xs.append(np.where(t <= 0, a + L * lo, c - L * lo))
        ws.append(0.5 * L * wt)
    return np.concatenate(xs), np.concatenate(ws)


def _interp_tab(pg, T, x):
    """T (Ns, Np) tabulata su pg -> (Ns, *x.shape), lineare in p"""
    i = np.clip(np.searchsorted(pg, x) - 1, 0, pg.size - 2)
    t = np.clip((x - pg[i]) / (pg[i + 1] - pg[i]), 0.0, 1.0)
    return T[:, i] * (1 - t) + T[:, i + 1] * t


def _chi_minore(Q):
    """chi_<(Q, tau = -s) = int d2p/(2pi)^2 G_dn(p, -s) G_up(|Q - p|, -s) sui nodi S_NODI: prodotto delle parti di buca.
    Radiale nell'impulso p del minoritario (pannelli tagliati al suo kF e dove l'anello |Q - p| = kF_up entra ed esce), angolo tagliato
    a phi* dove |Q - p| = kF_up (dentro il mare del maggioritario per phi < phi*): i gradini Z non vengono mai attraversati."""
    su, sd = _O["stati_p"]["up"], _O["stati_p"]["dn"]
    kfu, kfd, eps = su.kf, sd.kf, 1e-7
    pgu, hu = _O["pg"]["up"], _O["buca"]["up"]
    pgd, hd = _O["pg"]["dn"], _O["buca"]["dn"]
    bordi = np.unique(np.clip(np.array([0.0, kfd, abs(Q - kfu), Q + kfu, 0.5, 1.5, 3.0, 6.0, 12.0, P_CUT]), 0.0, P_CUT))
    bordi = bordi[np.concatenate(([True], np.diff(bordi) > 1e-9))]
    p, wp = _pannelli_ts(bordi, HP)
    pd_ = np.where(p < kfd, np.minimum(p, kfd - eps), np.maximum(p, kfd + eps))
    x01, w01 = _O["x01"], _O["w01"]
    out = np.zeros(S_NODI.size)
    for a in range(0, p.size, 48):
        pp = p[a:a + 48]
        den = 2 * Q * pp
        with np.errstate(all="ignore"):
            cs = np.where(den > 1e-300, (Q * Q + pp * pp - kfu * kfu) / np.where(den > 1e-300, den, 1.0),
                          np.where(Q * Q + pp * pp < kfu * kfu, -2.0, 2.0))
        fs = np.arccos(np.clip(cs, -1.0, 1.0))[:, None]                       # phi*
        f_in, w_in = fs * x01[None, :], fs * w01[None, :]
        f_out, w_out = fs + (np.pi - fs) * x01[None, :], (np.pi - fs) * w01[None, :]
        q2 = lambda f: np.sqrt(np.maximum(Q * Q + pp[:, None] ** 2 - 2 * Q * pp[:, None] * np.cos(f), 0.0))
        Au = (np.einsum("sij,ij->si", _interp_tab(pgu, hu, np.minimum(q2(f_in), kfu - eps)), w_in)
              + np.einsum("sij,ij->si", _interp_tab(pgu, hu, np.maximum(q2(f_out), kfu + eps)), w_out)) / np.pi
        out += (_interp_tab(pgd, hd, pd_[a:a + 48]) * Au) @ (wp[a:a + 48] * pp / (2 * np.pi))
    return out


def griglia_Q(kfu, kfd):
    """Q dove si calcola chi_<: fitta sotto ~3 (coppie di buche di quasiparticella fino a kF_up + kF_dn, spigoli a kF_up -+ kF_dn),
    logaritmica oltre (solo le code delle occupazioni)"""
    c1, c2 = abs(kfu - kfd), kfu + kfd
    d = np.array([1e-3, 3e-3, 0.01, 0.03, 0.06])
    qa = min(3.2, QC)
    q = np.concatenate(([1e-4], np.linspace(0.02, qa, int(os.environ.get("OCC_NQX", "100"))), c1 - d, c1 + d, [c1], c2 - d, c2 + d, [c2],
                        np.geomspace(qa, QC, 28)))
    return np.unique(q[(q > 0) & (q <= QC)])


def prepara(su_e, sd_e, su_p, sd_p, ks, paralleli=False):
    """tutto cio' che non dipende da k.  su_e/sd_e: G delle linee esterne (stato d'uscita); su_p/sd_p: la G che ha fatto Gamma (ingresso):
    partner (parti di particella) e chi_< (parti di buca).  Gamma^-1 dalla _P di sct_poli (qm, ginv, ...) o da GINV."""
    pesi()
    # parti di particella e di buca delle due specie su una griglia in p
    pmax = max(QC + max(ks), QC + P_CUT) + 1.0
    pg = {n: griglia_p(st, pmax) for n, st in (("up", su_p), ("dn", sd_p))}
    _O.update(est={"up": su_e, "dn": sd_e}, stati_p={"up": su_p, "dn": sd_p}, pg=pg)
    lavori = [(n, lato, i, min(i + 64, pg[n].size)) for n in ("up", "dn") for lato in (1, -1) for i in range(0, pg[n].size, 64)]
    pezzi = dict(zip([(a[0], a[1], a[2]) for a in lavori], _mappa(_tab, lavori, paralleli)))
    lato_ = lambda n, l: np.concatenate([pezzi[(n, l, i)] for i in range(0, pg[n].size, 64)], axis=1)
    xg, wg = np.polynomial.legendre.leggauss(NTH)
    x01, w01 = _pannelli_ts(np.array([0.0, 1.0]), HF)
    _O.update(par={n: (pg[n], lato_(n, 1)) for n in ("up", "dn")}, buca={n: lato_(n, -1) for n in ("up", "dn")},
              cth=np.cos(0.5 * np.pi * (xg + 1)), wth=0.5 * wg, x01=x01, w01=w01)
    for c in ("Xm0", "cXs0", "pin", "buca0", "Gs"):
        _O.pop(c, None)
    _O["dk"] = {n: _raccordo(n) for n in ("up", "dn")}
    bolla_buche(paralleli)


def bolla_buche(paralleli=False):
    """chi_< dalle tabelle di buca CORRENTI (_O["buca"]) e celle in Q di Gamma - Gamma_>.
    Alla prima chiamata (da prepara) le buche sono quelle dello stato: la loro chi_< sta gia' dentro la Gamma^-1 del ciclo e definisce
    il settore di particella  Gamma_>^-1 = Gamma^-1 - chi_<(stato),  che poi resta FERMO.  Alle chiamate successive (buche aggiornate da
    aggiorna_buche) Gamma^-1 = Gamma_>^-1 + chi_<(nuova) - pin, col pin che riporta il massimo statico dov'era (stessa distanza dalla
    criticita' del ciclo: il delta e' 1e-6, uno spostamento di chi_< di 1e-5 non ripinnato cambierebbe Gamma al massimo di 10 volte)."""
    su_p, sd_p = _O["stati_p"]["up"], _O["stati_p"]["dn"]
    qm = sp._P["qm"]
    sel = qm <= QC
    ql = qm[sel]
    Qm, dQ = 0.5 * (ql[:-1] + ql[1:]), np.diff(ql)
    fq = Qm / (2 * np.pi)
    # chi_<(Q, -s) -> chi_<(Q, i|O|) = conj(int ds e^{+i|O|s} chi_<(s)), poi sulla maglia
    QX = griglia_Q(su_p.kf, sd_p.kf)
    Xs = np.array(_mappa(_chi_minore, [float(Q) for Q in QX], paralleli)).T                 # (Ns, NQX)
    cXs = _coef(S_NODI, Xs)
    X = np.conj(pesi()[1] @ cXs)                                                             # (NE, NQX)
    ix = np.clip(np.searchsorted(QX, ql) - 1, 0, QX.size - 2)
    tx = np.clip((ql - QX[ix]) / (QX[ix + 1] - QX[ix]), 0.0, 1.0)[None, :]
    Xm = X[:, ix] * (1 - tx) + X[:, ix + 1] * tx                                             # (NE, Nq)
    # celle in Q: int dQ / Gamma^-1 con Gamma^-1 lineare nella cella, per Gamma e per Gamma_>
    g0 = (GINV or sp._gi_vec)(E_PAN)[:, sel]                                                  # Gamma^-1(Q, +i|O|) del ciclo; a -|O| il coniugato
    if "Xm0" not in _O:
        _O.update(Xm0=Xm, cXs0=cXs, pin=0.0)
    gp = g0 - _O["Xm0"]
    if Xm is not _O["Xm0"]:
        _O["pin"] = float(np.max((gp + Xm)[0].real) - np.max(g0[0].real))
    gp = gp - _O["pin"]                  # Gamma_>^-1: la costante del pin e' dell'accoppiamento, sta in Gamma e in Gamma_>
    g = gp + Xm

    def celle(y):
        y0, y1 = y[:, :-1], y[:, 1:]
        r = y1 / y0
        with np.errstate(all="ignore"):
            v = np.log(r) / (y1 - y0)
        return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (y0 + y1), v) * dQ[None, :]

    d_ = (gp - g) / (g * gp)                                                                 # Gamma - Gamma_> ai nodi
    piccolo = (np.abs((gp - g) / g) < 1e-4)
    piccolo = piccolo[:, :-1] & piccolo[:, 1:]
    # dove chi_< << Gamma^-1 la differenza dei due logaritmi perderebbe cifre: li' l'integrando e' liscio e bastano i trapezi
    CD = np.where(piccolo, 0.5 * (d_[:, :-1] + d_[:, 1:]) * dQ[None, :], celle(g) - celle(gp)) * fq[None, :]
    qc = np.unique(np.concatenate((np.linspace(0.0, min(4.0, QC), int(os.environ.get("OCC_NQC_LIN", "260"))),
                                   np.geomspace(min(4.0, QC), QC, int(os.environ.get("OCC_NQC_LOG", "90"))))))
    iq = np.clip(np.searchsorted(qc, Qm) - 1, 0, qc.size - 2)
    tq = (Qm - qc[iq]) / (qc[iq + 1] - qc[iq])
    Pq = np.zeros((Qm.size, qc.size))                     # proiezione celle -> nodi qc (trasposta dell'interpolazione lineare)
    Pq[np.arange(Qm.size), iq] = 1 - tq
    Pq[np.arange(Qm.size), iq + 1] += tq
    _O.update(CD=CD, CF=(celle(g) * fq[None, :]) if VECCHIA else None, qc=qc, iq=iq, tq=tq, QX=QX, Xs=Xs, X=X,
              sel=sel, dQ=dQ, fq=fq, ix=ix, tx=tx, Pq=Pq, cXs=cXs)


def media_lato(pg, T, kf_par, Q, k, eps=1e-7):
    """< T(|Q - k|, s) >_theta su (s, Q) per una tabella T (Ns, Np) del partner (parte di buca o di particella): l'angolo e' tagliato a
    phi* dove |Q - k| = kF del partner, perche' li' le due parti hanno il gradino Z; tanh-sinh sui due pezzi."""
    x01, w01 = _O["x01"], _O["w01"]
    den = 2 * Q * k
    cs = np.where(den > 1e-300, (Q * Q + k * k - kf_par ** 2) / np.where(den > 1e-300, den, 1.0), np.where(Q * Q + k * k < kf_par ** 2, -2.0, 2.0))
    fs = np.arccos(np.clip(cs, -1.0, 1.0))[:, None]
    f_in, w_in = fs * x01[None, :], fs * w01[None, :]
    f_out, w_out = fs + (np.pi - fs) * x01[None, :], (np.pi - fs) * w01[None, :]
    out = np.empty((T.shape[0], Q.size))
    for a in range(0, Q.size, 64):
        sl = slice(a, a + 64)
        q2 = lambda f: np.sqrt(np.maximum(Q[sl, None] ** 2 + k * k - 2 * Q[sl, None] * k * np.cos(f), 0.0))
        out[:, sl] = (np.einsum("sij,ij->si", _interp_tab(pg, T, np.minimum(q2(f_in[sl]), kf_par - eps)), w_in[sl])
                      + np.einsum("sij,ij->si", _interp_tab(pg, T, np.maximum(q2(f_out[sl]), kf_par + eps)), w_out[sl])) / np.pi
    return out


def _nk(a):
    """n_s(k) fedele per un k (specie s esterna, partner sb): (sottratta, non sottratta o nan)"""
    k, s = a
    sb = "dn" if s == "up" else "up"
    g2 = conv_tau(g_tau(_O["est"][s], np.array([k]))[:, 0])                                            # (Ns,), g2(0) = 0
    pg, gp = _O["par"][sb]
    Kh = trasf_s(g2[:, None] * media_lato(pg, gp, _O["stati_p"][sb].kf, _O["qc"], k))                  # (NE, Nqc): K(i|O|)
    iq, tq = _O["iq"], _O["tq"]
    Kc = (1 - tq)[None, :] * Kh[:, iq] + tq[None, :] * Kh[:, iq + 1]                                    # (NE, Ncelle)
    # i pannelli a -|O| sono i coniugati: int su tutto l'asse = 2 Re del pannello positivo
    n = simpson(np.sum(_O["CD"] * Kc, axis=1) * E_PAN, x=np.log(E_PAN)).real / np.pi
    nv = simpson(np.sum(_O["CF"] * Kc, axis=1) * E_PAN, x=np.log(E_PAN)).real / np.pi if _O["CF"] is not None else np.nan
    return float(n), float(nv)


def _prep_sigma(a):
    """per un k: coefficienti (spline in s) delle medie angolari delle parti di buca e di particella del partner sui nodi qc"""
    k, s = a
    sb = "dn" if s == "up" else "up"
    pg = _O["pg"][sb]
    kfp = _O["stati_p"][sb].kf
    return (_coef(S_NODI, media_lato(pg, _O["buca"][sb], kfp, _O["qc"], k)), _coef(S_NODI, media_lato(pg, _O["par"][sb][1], kfp, _O["qc"], k)))


def _sigma_w(a):
    """Sigma_>(k, iw) e Sigma_<(k, iw) per tutti i k di una specie a una w, senza cancellazioni:
        Sigma_> = Gamma (x) G_<(partner)                (mare di Fermi del partner: parte di particella di Sigma)
        Sigma_< = [Gamma - Gamma_>] (x) G_>(partner)    (coppie buca-buca: parte di buca di Sigma)
    Il termine Gamma_> (x) G_>, zero in esatto, non si calcola (nel ciclo vale ~ +320 - 320 e lascia l'errore).  Pannelli in Omega
    ancorati a 0 e a w (come _sig_w del ciclo), celle in Q, noccioli del partner dalle tabelle in tau (Filon)."""
    s, w = a
    ch, cg = _O["sig_coef"][s]
    sel, dQ, fq, ix, tx, Pq = _O["sel"], _O["dQ"], _O["fq"], _O["ix"], _O["tx"], _O["Pq"]
    e = np.geomspace(1e-10, 1e7, int(os.environ.get("OCC_NSE", "240")))
    pan = [(0.0, -1.0, e), (w, 1.0, e)]
    if w > 0:
        mm = np.geomspace(1e-10, 0.5 * w, int(os.environ.get("OCC_NSM", "120")))
        pan += [(0.0, 1.0, mm), (w, -1.0, mm)]
    gi = GINV or sp._gi_vec

    def celle(y):
        y0, y1 = y[:, :-1], y[:, 1:]
        r = y1 / y0
        with np.errstate(all="ignore"):
            v = np.log(r) / (y1 - y0)
        return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (y0 + y1), v) * dQ[None, :]

    mag, mino = np.zeros(len(ch), dtype=complex), np.zeros(len(ch), dtype=complex)
    for anc, sg, ee in pan:
        Om = anc + sg * ee
        fo = filon_cubica(S_NODI, np.abs(Om))

        def chi(c):                                                                 # chi_<(Q, i Omega) sulla maglia
            Xo = np.conj(fo @ c)
            Xo = np.where((Om < 0)[:, None], np.conj(Xo), Xo)
            return Xo[:, ix] * (1 - tx) + Xo[:, ix + 1] * tx

        X0 = chi(_O["cXs0"])
        gp = gi(Om)[:, sel] - X0 - _O["pin"]                                        # Gamma_>^-1: settore di particella, fermo
        g = gp + (X0 if _O["cXs"] is _O["cXs0"] else chi(_O["cXs"]))                # Gamma^-1 con le buche correnti
        d_ = (gp - g) / (g * gp)
        pic = np.abs((gp - g) / g) < 1e-4
        pic = pic[:, :-1] & pic[:, 1:]
        CG = (celle(g) * fq[None, :]) @ Pq                                          # (NO, Nqc)
        CD = (np.where(pic, 0.5 * (d_[:, :-1] + d_[:, 1:]) * dQ[None, :], celle(g) - celle(gp)) * fq[None, :]) @ Pq
        nu = Om - w
        Wn = filon_cubica(S_NODI, np.abs(nu))                                       # int ds e^{+i|nu|s} ...
        neg = (nu < 0)[:, None]
        for i in range(len(ch)):
            Ab = np.conj(Wn @ ch[i])                                                # <G_<>(i nu) = int ds e^{-i nu s} <h>, nu > 0
            Ap = Wn @ cg[i]                                                         # <G_>>(i nu) = int ds e^{+i nu s} <g>, nu > 0
            Ab, Ap = np.where(neg, np.conj(Ab), Ab), np.where(neg, np.conj(Ap), Ap)
            mag[i] += simpson(np.sum(CG * Ab, axis=1) * ee, x=np.log(ee))
            mino[i] += simpson(np.sum(CD * Ap, axis=1) * ee, x=np.log(ee))
    return mag / (2 * np.pi), mino / (2 * np.pi)


def sigma_pulita(specie, ks, ws, paralleli=False):
    """Sigma_>(k, iw), Sigma_<(k, iw) su (ks, ws) per una specie: (Nk, Nw) complessi ciascuna.  Prima prepara()."""
    _O.setdefault("sig_coef", {})
    c = _mappa(_prep_sigma, [(float(k), specie) for k in ks], paralleli)
    _O["sig_coef"][specie] = ([x[0] for x in c], [x[1] for x in c])
    r = _mappa(_sigma_w, [(specie, float(w)) for w in ws], paralleli)
    return np.array([x[0] for x in r]).T, np.array([x[1] for x in r]).T


def gamma_minore_tau():
    """Gamma^<(Q, tau = -s) = int dO/2pi e^{+iOs} [Gamma - Gamma_>](Q, iO) = (1/pi) Re int_0^inf dO e^{iOs} [...] sui nodi S_NODI,
    integrata sulle celle in Q (pesi d2Q/(2pi)^2 inclusi) e proiettata sui nodi qc: (Ns, Nqc).  E' il propagatore delle coppie di buche:
    a s = 0, sommato su Q, e' la densita' di coppie (il contatto)."""
    if "F" not in _O:
        _O["F"] = filon_cubica(E_PAN, S_NODI)
    return (_O["F"] @ _coef(E_PAN, _O["CD"] @ _O["Pq"])).real / np.pi


def _nodi_u():
    """nodi e pesi in u su [0, s_max]: Gauss-Legendre su pannelli geometrici (per la correlazione in tau)"""
    if "U" not in _O:
        xg, wg = np.polynomial.legendre.leggauss(int(os.environ.get("OCC_NGU", "8")))
        b = np.concatenate(([0.0], np.geomspace(S_NODI[1], S_NODI[-1], int(os.environ.get("OCC_NPU", "96")) + 1)))
        _O["U"] = np.concatenate([a + 0.5 * (c - a) * (xg + 1) for a, c in zip(b[:-1], b[1:])])
        _O["WU"] = np.concatenate([0.5 * (c - a) * wg for a, c in zip(b[:-1], b[1:])])
    return _O["U"], _O["WU"]


def _in_s(f, x):
    """f tabulata su S_NODI -> f(x), x >= 0: cubica in ln s, lineare sotto il primo nodo, zero oltre l'ultimo"""
    v = CubicSpline(np.log(S_NODI[1:]), f[1:])(np.log(np.clip(x, S_NODI[1], S_NODI[-1])))
    v = np.where(x < S_NODI[1], f[0] + (f[1] - f[0]) * x / S_NODI[1], v)
    return np.where(x > S_NODI[-1], 0.0, v)


def corr_tau(g2, f):
    """h(t) = int_0^inf du g2(u) f(t + u) sui nodi t = S_NODI"""
    U, WU = _nodi_u()
    return _in_s(f, S_NODI[:, None] + U[None, :]) @ (_in_s(g2, U) * WU)


def _buca_nuova(a):
    """parte di buca di G_s(p, tau = -t) per p > kF, al primo ordine nella parte di buca di Sigma (senza cancellazioni):
        h(p, t) = int_0^inf du g2_s(p, u) Sigma_<(p, -(t + u)),   Sigma_<(p, -s) = sum_Q Gamma^<(Q, -s) < g_sb(|Q - p|, s) >_theta
    (la linea entra come particella, Sigma_< la riporta indietro di s nel tempo, esce come particella: g2 e' la convoluzione delle due
    parti di particella).  A t = 0 e' l'occupazione n(p) della formula K di _nk (stesso integrale, fatto in tau)."""
    p, s = a
    sb = "dn" if s == "up" else "up"
    g2 = conv_tau(g_tau(_O["est"][s], np.array([p]))[:, 0])
    pg, gpar = _O["par"][sb]
    sig = np.sum(_O["Gs"] * media_lato(pg, gpar, _O["stati_p"][sb].kf, _O["qc"], p), axis=1)          # Sigma_<(p, -s), (Ns,)
    return corr_tau(g2, sig)


# Raccordo: le buche pulite (primo ordine in Sigma_<) sostituiscono quelle dello stato da kF + dk in su.  Il primo ordine sbaglia di
# ~ -0.8 n(k) relativo (a P .97, maggioritario: -5% dove n = 0.066, -3% a 0.04, -1.2% a 0.02), mentre Dyson dello stato fuori da kF
# peggiora subito (-4% a kF + 0.02, -8% a + 0.1, -17% a + 0.2, -27% a + 0.5; minoritario +15-19% ovunque): quindi dk e' il primo
# punto oltre kF + DK_MIN dove l'occupazione scende sotto N_SOGLIA (al piu' DK_MAX).  OCC_DK_UP / OCC_DK_DN / OCC_DK lo fissano a mano.
DK_FISSO = {s: os.environ.get(f"OCC_DK_{s.upper()}", os.environ.get("OCC_DK")) for s in ("up", "dn")}
DK_MIN, DK_MAX = float(os.environ.get("OCC_DK_MIN", "0.03")), float(os.environ.get("OCC_DK_MAX", "0.3"))
N_SOGLIA = float(os.environ.get("OCC_N_SOGLIA", "0.03"))


def _raccordo(s):
    """dk del raccordo per la specie s, dall'occupazione di Dyson dello stato (tabelle di buca dello stato a s = 0)"""
    if DK_FISSO[s] is not None:
        return float(DK_FISSO[s])
    kf, pg, n0 = _O["stati_p"][s].kf, _O["pg"][s], _O["buca"][s][0]
    m = (pg >= kf + DK_MIN) & (pg <= kf + DK_MAX)
    ok = np.flatnonzero(n0[m] < N_SOGLIA)
    return float(pg[m][ok[0]] - kf) if ok.size else DK_MAX


def aggiorna_buche(paralleli=False):
    """Tabelle di buca oltre kF + dk (_raccordo) ricalcolate dalla Sigma_< corrente (_buca_nuova) su una griglia geometrica in p e interpolate
    sulla griglia delle tabelle (ln h lineare in p^2: h ~ n(p) e^{-(p^2 + ...) s}).  Sotto kF + dk restano quelle dello stato
    (Dyson: li' il ciclo e' preciso e il primo ordine non vale).  Ritorna {specie: (p, n(p))} sulla griglia geometrica."""
    if "buca0" not in _O:
        _O["buca0"] = {n: _O["buca"][n] for n in ("up", "dn")}
    _O["Gs"] = gamma_minore_tau()
    npc = int(os.environ.get("OCC_NPC", "56"))
    pc = {n: np.geomspace(_O["stati_p"][n].kf + _O["dk"][n], _O["pg"][n][-1], npc) for n in ("up", "dn")}
    H = _mappa(_buca_nuova, [(float(p), n) for n in ("up", "dn") for p in pc[n]], paralleli)
    out, nuove = {}, {}
    for j, n in enumerate(("up", "dn")):
        Hn = np.array(H[j * npc:(j + 1) * npc]).T                                  # (Ns, npc)
        pg = _O["pg"][n]
        m = pg >= pc[n][0]
        x, xc = pg[m] ** 2, pc[n] ** 2
        i = np.clip(np.searchsorted(xc, x) - 1, 0, npc - 2)
        t = np.clip((x - xc[i]) / (xc[i + 1] - xc[i]), 0.0, 1.0)[None, :]
        lh = np.log(np.maximum(Hn, 1e-300))
        nuove[n] = np.concatenate((_O["buca0"][n][:, ~m], np.exp(lh[:, i] * (1 - t) + lh[:, i + 1] * t)), axis=1)
        out[n] = (pc[n], Hn[0].copy())
    _O["buca"] = nuove
    return out


def buche_autoconsistenti(paralleli=False, nit=None, tol=None, eco=None):
    """Punto fisso del settore di buca a settore di particella fermo (12 nov).
    Nello stato del ciclo le parti di buca lontano da kF sono sbagliate (a P .97 quella del minoritario e' gonfiata del 27-47% gia' a
    k < 3 e di fattori 3-16 oltre k = 16; integrata fino a k = 37 fa 3.7 volte la densita' di Luttinger): la chi_< fatta con quelle
    tabelle non e' coerente con l'occupazione che ne esce.  Qui si itera  buche -> chi_< -> Gamma - Gamma_> -> Sigma_< -> buche  finche'
    l'occupazione smette di cambiare; Gamma_> (cioe' Gamma^-1 del ciclo meno la chi_< dello stato), le parti di particella e le buche
    entro kF + dk restano quelle dello stato.  Ritorna la storia [{specie: (p, n(p))}]."""
    nit = int(os.environ.get("OCC_NIT", "12")) if nit is None else nit
    tol = float(os.environ.get("OCC_TOL", "2e-3")) if tol is None else tol
    storia = []
    for it in range(nit):
        r = aggiorna_buche(paralleli)
        bolla_buche(paralleli)
        storia.append(r)
        I = {n: float(np.trapezoid(r[n][0] ** 2 * r[n][1], np.log(r[n][0]))) for n in r}       # int p n dp oltre kF + DK
        if eco:
            eco(it, r, I)
        if it and all(abs(I[n] / I0[n] - 1) < tol for n in I):
            break
        I0 = I
    return storia


W_ORD = np.concatenate(([0.0], np.geomspace(1e-4, 3e4, int(os.environ.get("OCC_NWO", "44")))))


def n_tutti_ordini(specie, st, ks, paralleli=False):
    """n(k) a TUTTI gli ordini, senza cancellazioni; per k > kF, nella parte di buca di Sigma:
        G = 1 / (G_rif^-1 - dSigma_<),   G_rif = 1 / (iw - xi - [Sigma_>(k, iw) - Sigma_>(kF, 0)] - [Sigma_<(k, 0) - Sigma_<(kF, 0)]),
        dSigma_<(iw) = Sigma_<(k, iw) - Sigma_<(k, 0).
    G_rif ha solo energie positive (la sua autoenergia e' di particella piu' una costante, e xi + D0(k) > 0 fuori da kF): occupazione
    zero esatta.  Quindi n(k) = int dw/2pi [G - G_rif] = (1/pi) int_0^inf dw Re[ dSigma_< G_rif^2 / (1 - dSigma_< G_rif) ]:
    l'integrando e' gia' piccolo come n(k), gli errori di analiticita' del pezzo grande entrano solo in modo relativo.
    Per k < kF vale la formula a specchio (riferimento di sola buca, occupazione 1; perturbazione la parte dinamica di Sigma_>):
    da' lo svuotamento 1 - n(k) dentro il mare di Fermi senza passare da Dyson.  Verificato a .97: coincide col primo ordine (formula K)
    entro l'1.5% da kF + 0.2 in su per le due specie, mentre Dyson dello stato sbaglia del 12-57% (12 nov)."""
    ks = np.asarray(ks, float)
    kk = np.append(ks, st.kf)
    Sm, Sn = sigma_pulita(specie, kk, W_ORD, paralleli)                    # (Nk + 1, Nw)
    s0 = Sm[-1, 0].real + Sn[-1, 0].real                                    # Sigma(kF, 0)
    w = W_ORD[1:]
    lw = np.log(w)
    out = np.empty(ks.size)
    for i, k in enumerate(ks):
        xi = k * k - st.kf ** 2
        # fuori da kF: riferimento di sola particella (Sigma_> dinamica + Sigma_< statica), occupazione 0, perturbazione dSigma_<;
        # dentro kF, a specchio: riferimento di sola buca (Sigma_< dinamica + Sigma_> statica), occupazione 1, perturbazione dSigma_>
        A, B = (Sm, Sn) if k > st.kf else (Sn, Sm)
        Gr = 1.0 / (1j * w - xi - (A[i, 1:] - A[-1, 0].real) - (B[i, 0].real - B[-1, 0].real))
        dS = B[i, 1:] - B[i, 0].real
        f = (dS * Gr * Gr / (1 - dS * Gr)).real
        # code: [0, w0] costante; oltre w_max l'integrando vale -Re dSigma / w^2 (dSigma varia piano: Sigma_> decade come 1/ln w)
        v = (simpson(f * w, x=lw) + f[0] * w[0] - dS[-1].real / w[-1]) / np.pi
        out[i] = v if k > st.kf else 1.0 + v
    return out, dict(k=kk, Sm=Sm, Sn=Sn, s0=s0)


class Statico:
    """stessa interfaccia di sct_poli.Stato con D(k, iw) = D0(k): G a un polo (prove)"""

    def __init__(self, st):
        self.kf, self.kt, self.d0 = st.kf, st.kt, st.d0

    def D(self, w, k):
        k = np.atleast_1d(k)
        return np.broadcast_to(self.d0(np.clip(k, self.kt[0], self.kt[-1]))[None, :] + 0j, (w.size, k.size)).copy()


def n_fedele(ks, specie=("up", "dn"), paralleli=False):
    """{specie: n(k) sui ks}, {specie: n(k) non sottratta}; prima prepara()"""
    v = np.array(_mappa(_nk, [(float(k), s) for s in specie for k in ks], paralleli))
    return ({s: v[i * len(ks):(i + 1) * len(ks), 0] for i, s in enumerate(specie)},
            {s: v[i * len(ks):(i + 1) * len(ks), 1] for i, s in enumerate(specie)})


def a0_di(su, sd):
    return lambda k: su.d0(np.clip(k, su.kt[0], su.kt[-1])) + sd.d0(np.clip(k, sd.kt[0], sd.kt[-1])) - (su.kf ** 2 + sd.kf ** 2)


def _loglog(x, xp, fp):
    return np.exp(np.interp(np.log(x), np.log(xp), np.log(np.maximum(fp, 1e-300))))


def densita_fedele(su_e, sd_e, su_p, sd_p, paralleli=False):
    """n/lib per specie col settore di buca autoconsistente (buche_autoconsistenti):
        [0, kF + dk]              n(k) di Dyson dello stato (li' il ciclo e' preciso; dentro c'e' il gradino di quasiparticella),
        [kF + dk, K_MAX]          buche pulite al punto fisso (dk per specie: _raccordo),
        oltre K_MAX               coda di Tan C / (k^2 + a0/2)^2 con C = R(K_MAX).
    Ritorna dict: k (griglia d'uscita comune), kchk (oltre K_MAX, per vedere che R resta piatto), pin, passate, e per specie
    nF (occupazione usata: Dyson sotto kF + DK, buche pulite sopra), RF, nG / RG (Dyson dello stato), n1 / R1 (prima passata: buche
    dello stato dentro chi_<, la vecchia "fedele"), i pezzi mare / ponte / fuori / coda, nlib e nlib1 (prima passata)."""
    t0 = time.time()
    prepara(su_e, sd_e, su_p, sd_p, [K_MAX], paralleli=paralleli)
    storia = buche_autoconsistenti(paralleli)
    a0 = a0_di(su_e, sd_e)
    ka = {s: st.kf + _O["dk"][s] for s, st in (("up", su_e), ("dn", sd_e))}
    kmin, pmax = min(ka.values()), min(_O["pg"]["up"][-1], _O["pg"]["dn"][-1])
    kf_ = np.unique(np.concatenate((np.geomspace(kmin, K_MAX, int(os.environ.get("OCC_NK", "40"))), [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0])))
    kf_ = kf_[(kf_ >= kmin - 1e-12) & (kf_ <= K_MAX + 1e-12)]
    kchk = np.array([x for x in (20.0, 24.0, 32.0) if K_MAX < x < pmax])
    w = lambda k: (k ** 2 + a0(k) / 2) ** 2
    out = {"k": kf_, "kchk": kchk, "pin": _O["pin"], "passate": len(storia), "dk": _O["dk"]["up"], "dk_dn": _O["dk"]["dn"]}
    for s, st in (("up", su_e), ("dn", sd_e)):
        nl = st.kf ** 2 / (4 * np.pi)
        pg, n0 = _O["pg"][s], _O["buca0"][s][0]                       # Dyson dello stato: la sua parte di buca a tau = 0^-
        I = lambda a, b: (lambda x: np.trapezoid(x * np.interp(x, pg, n0), x) / (2 * np.pi))(
            np.unique(np.concatenate(([a, b], pg[(pg > a) & (pg < b)]))))
        mare, ponte = I(0.0, st.kf - 1e-9), I(st.kf + 1e-9, ka[s])
        pezzi = {}
        for nome, (pc, nc) in (("fisso", storia[-1][s]), ("prima", storia[0][s])):
            kk = np.unique(np.concatenate((pc[pc < K_MAX], [K_MAX])))
            nn = _loglog(kk, pc, nc)
            fuori = np.trapezoid(kk ** 2 * nn, np.log(kk)) / (2 * np.pi)
            C = float(nn[-1] * w(K_MAX))
            coda = C / (4 * np.pi * (K_MAX ** 2 + a0(K_MAX) / 2))
            nk = np.where(kf_ >= ka[s], _loglog(np.maximum(kf_, pc[0]), pc, nc), np.interp(kf_, pg, n0))
            pezzi[nome] = dict(fuori=fuori / nl, coda=coda / nl, C=C, nlib=(mare + ponte + fuori + coda) / nl, n=nk,
                               nchk=_loglog(kchk, pc, nc) if kchk.size else kchk)
        fi, pr = pezzi["fisso"], pezzi["prima"]
        nG = np.interp(kf_, pg, n0)
        out[s] = dict(nG=nG, RG=nG * w(kf_), nF=fi["n"], RF=fi["n"] * w(kf_), Rchk=fi["nchk"] * w(kchk) if kchk.size else kchk,
                      n1=pr["n"], R1=pr["n"] * w(kf_), C=fi["C"], mare=mare / nl, ponte=ponte / nl, fuori=fi["fuori"], coda=fi["coda"],
                      nlib=fi["nlib"], nlib1=pr["nlib"], a2=a0(kf_) / 2)
    out["tempo"] = time.time() - t0
    return out


def riga_log(of):
    """pezzo della riga di log del ciclo (stesso formato di prima: k_x ora e' il dk del raccordo del maggioritario)"""
    kk = [4.0, 8.0, 12.0, K_MAX]
    R = {s: "/".join(f"{np.interp(k, of['k'], of[s]['RF']):.4g}" for k in kk) for s in ("up", "dn")}
    return (f" | fedele k_x {of['dk']:.3f} K_MAX {K_MAX:g}: n/lib up {of['up']['nlib']:.4f} dn {of['dn']['nlib']:.4f}"
            f" R(4,8,12,{K_MAX:g}) up {R['up']} dn {R['dn']} ({of['tempo']:.0f} s)")


def stampa(tag, of, P):
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    righe = [f"{tag}  occupazione fedele, buche autoconsistenti (Q < {QC:g}, K_MAX {K_MAX:g}, {of['tempo']:.0f} s)"]
    sel = np.isin(np.round(of["k"], 6), np.round([0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, K_MAX], 6))
    righe.append("    k:            " + " ".join(f"{k:9.2f}" for k in of["k"][sel]) + "   | " + " ".join(f"{k:6.0f}" for k in of["kchk"]))
    for s in ("up", "dn"):
        d = of[s]
        righe.append(f"    n dalla G {s}: " + " ".join(f"{x:9.3e}" for x in d["nG"][sel]))
        righe.append(f"    n fedele  {s}: " + " ".join(f"{x:9.3e}" for x in d["nF"][sel]))
        righe.append(f"    R dalla G {s}: " + " ".join(f"{x:9.4f}" for x in d["RG"][sel]))
        righe.append(f"    R prima p {s}: " + " ".join(f"{x:9.4f}" for x in d["R1"][sel]))
        righe.append(f"    R fedele  {s}: " + " ".join(f"{x:9.4f}" for x in d["RF"][sel]) + "   | " + " ".join(f"{x:6.3f}" for x in d["Rchk"]))
    for s in ("up", "dn"):
        d = of[s]
        righe.append(f"    n/lib {s} = {d['nlib']:.4f}   (mare {d['mare']:.4f} | kF..kF+{of['dk' if s == 'up' else 'dk_dn']:.3f} {d['ponte']:.4f} | buche fino a {K_MAX:g} "
                     f"{d['fuori']:.4f} | coda {d['coda']:.4f})   prima passata {d['nlib1']:.4f}")
    pe = lambda a, b: (a * ku ** 2 - b * kd ** 2) / (a * ku ** 2 + b * kd ** 2)
    righe.append(f"    P_eff = {pe(of['up']['nlib'], of['dn']['nlib']):.4f}   (prima passata {pe(of['up']['nlib1'], of['dn']['nlib1']):.4f})")
    righe.append(f"    buche: {of['passate']} passate, pin {of['pin']:+.3e} (g {-4 * np.pi * of['pin']:+.1e})")
    return righe


def gamma_inv(tag, P, tu, td, su, sd, out):
    """Gamma^-1 sulla maglia come in sct_poli.passo (come tan_c.gamma_inv; tabella della bolla in cache out/tab_<tag>.npz)"""
    import mini_sct as m
    import sct_radiale as sr
    from scipy.interpolate import PchipInterpolator
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    q = np.unique(m.righe_q(mu, md))
    f = f"{out}/tab_{tag}{os.environ.get('OCC_TAB_SUF', '')}.npz"
    # la cache vale solo per lo STESSO stato (impronta dei dati: le date dei file non bastano, rsync le conserva e una tabella fatta da
    # un'iterazione precedente sembrava buona: Gamma all'anello sbagliata del 2%, Sigma_dn del 2.5%; 12 nov), le stesse righe Q e gli
    # stessi nodi Omega (la forma non basta: 100 nodi fino a 600 o fino a 1000)
    import hashlib
    imp = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in (tu["d"], td["d"], tu["d0"], td["d0"]))).hexdigest()
    z_ = np.load(f) if os.path.exists(f) else None
    if z_ is not None and "omg" in z_.files and "impronta" in z_.files and str(z_["impronta"]) == imp \
            and z_["omg"].shape == m.OMG.shape and np.allclose(z_["omg"], m.OMG) and z_["q"].shape == q.shape and np.allclose(z_["q"], q):
        tab = z_["tab"]
    else:
        t0 = time.time()
        tab = sp.tabella_pi(q, m.OMG, su, sd)
        np.savez(f, tab=tab, omg=m.OMG, q=q, impronta=imp)
        print(f"  bolla {q.size}x{m.OMG.size} in {time.time() - t0:.0f} s", flush=True)
    qm = m.maglia_q(mu, md, q)
    # interpolazione in Q dalle righe della bolla alla maglia.  Pchip (come il ciclo) NON e' lineare nei dati: i pesi cambiano da colonna
    # a colonna in Omega e fra Re e Im, quindi rompe l'analiticita' in Omega; la spline cubica e la lineare hanno pesi fissi e la
    # conservano (Gamma^-1 interpolata = combinazione fissa di funzioni analitiche).  OCC_GQ = pchip | cubica | lineare
    gq = os.environ.get("OCC_GQ", "pchip")

    def iq(y):
        if gq == "cubica":
            from scipy.interpolate import CubicSpline
            return CubicSpline(q, y)(qm)
        if gq == "lineare":
            return np.interp(qm, q, y.real) + (1j * np.interp(qm, q, y.imag) if np.iscomplexobj(y) else 0.0)
        return PchipInterpolator(q, y.real)(qm) + (1j * PchipInterpolator(q, y.imag)(qm) if np.iscomplexobj(y) else 0.0)

    p0 = np.real(iq(tab[:, 0].real))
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
        ginv[:, j] = iq(y) - rm
    ginv[:, 0] = ginv[:, 0].real + 1e-14j
    ginv = ginv - ref - m.DELTA
    om_ = np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))
    a0 = np.maximum(qm * qm / 2 - (mu + md) + sh, amin)
    sp._P.update(qm=qm, ginv=ginv, lx=np.log(om_), om_=om_, a0=a0, jc=int(np.searchsorted(om_, oc)),
                 h=ginv + np.log(a0[:, None] - 1j * om_[None, :]) / (8 * np.pi))
    return qm


def main():
    import sct_radiale as sr
    R = os.environ.get("TAN_R", "out/report_20261103/mini_sct")
    OUT = os.environ.get("TAN_OUT", "out/report_20261110")
    os.makedirs(OUT, exist_ok=True)
    tutte = []
    for tag in sys.argv[1:]:
        P = float(tag[1:5])
        ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
        z = np.load(f"{R}/{tag}.npz")
        tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
        td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
        su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
        sp._P.update(su=su, sd=sd)
        gamma_inv(tag, P, tu, td, su, sd, OUT)
        of = densita_fedele(su, sd, su, sd, paralleli=True)
        imp = " ".join(f"{v}={os.environ.get(v, '-')}" for v in ("OMG_MAX", "NOMG", "GI_CUBICA", "G_CODA", "OCC_QC", "OCC_NE", "OCC_GQ", "OCC_TAB_SUF",
                                                                 "OCC_DK", "OCC_KMAX"))
        r = stampa(tag, of, P)
        r[0] += f"   [{imp}]"
        print("\n".join(r), flush=True)
        tutte += r
        # n(k) fedele e dalla G salvati per i confronti (confronto_pipeline.py li sovrappone alla pipeline)
        sal = dict(k=of["k"], kchk=of["kchk"], K_MAX=K_MAX, imp=imp, dk=of["dk"], dk_dn=of["dk_dn"], pin=of["pin"], passate=of["passate"])
        for s in ("up", "dn"):
            for c in ("nG", "nF", "RF", "RG", "Rchk", "n1", "R1", "nlib", "nlib1", "mare", "ponte", "fuori", "coda", "a2"):
                sal[f"{c}_{s}"] = of[s][c]
        np.savez(f"{OUT}/occ_{tag}{os.environ.get('OCC_TAB_SUF', '')}{os.environ.get('OCC_SAL', '')}.npz", **sal)
    f = f"{OUT}/occupazione_{sys.argv[1]}_{sys.argv[-1]}.txt"
    open(f, "w").write("\n".join(tutte) + "\n")
    print(f"tabella {f}")


if __name__ == "__main__":
    main()
