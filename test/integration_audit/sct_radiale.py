#!/usr/bin/env python3
"""Ciclo SCT indipendente con Sigma(k, iw) completa, T = 0, Matsubara, simmetria radiale (4 nov 2026).  Nessuna griglia, KK, taper,
sottrazione o tabella della pipeline; Luttinger imposto come in pipeline (kF = sqrt(mu)).
  G_s(k, iw)^-1 = iw - (k^2 - mu_s) - D_s(k, iw),   D_s(k, iw) = Sigma_s(k, iw) - Sigma_s(kF_s, 0),  D_s(k, -iw) = conj
  Pi(Q, iO) = int dw/2pi int d2k/(2pi)^2 G_up(k, iw) G_dn(Q-k, iO-iw)
            = Pi con D locale (D_s(kF, iw), integrale radiale analitico) + differenza numerica con / senza dipendenza da k, stessi nodi
  Gamma^-1(Q, iO) = Pi(Q, iO) - Pi(Q_pin, 0) - delta
  Sigma_s(k, iw) = int dO/2pi int Q dQ/2pi Gamma(Q, iO) A_p(Q, k, O - w),  A_p = (1/pi) int_0^pi dth G_p(|Q - k|, i(O - w))
In Q: Gamma^-1 lineare a tratti su maglia fitta e integrale di 1/Gamma^-1 sulla cella in forma chiusa.
Uso (radice di SLIM): python3 test/integration_audit/sct_radiale.py P qff|max N TAG [FILE.npz di mini_sct per partire]
      python3 test/integration_audit/sct_radiale.py prova P     controlli: A numerica contro forma chiusa, Eq. 52, passo locale
Env: WORKERS NTHK NWD NKC NKT NA NU ALPHA DELTA + griglie di mini_sct (NTH NW NOMG NWT)"""
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator

import mini_sct as m

SIMPSON = os.environ.get("SIG_QUAD", "trap") == "simpson"
KSIMP = os.environ.get("DPI_KQUAD", "trap") == "simpson"

NTHK = int(os.environ.get("NTHK", "80"))
NWD = int(os.environ.get("NWD", "70"))
NKC = int(os.environ.get("NKC", "30"))
NKC_DN = int(os.environ.get("NKC_DN", "0")) or None        # nodi attorno al cerchio minoritario in dPi; 0 = come NKC
DPI_WMIN = float(os.environ.get("DPI_WMIN", "1e-11"))     # primo nodo in w di dPi
NKT = int(os.environ.get("NKT", "14"))
NA = int(os.environ.get("NA", "30"))
NU = int(os.environ.get("NU", "90"))
ALPHA = float(os.environ.get("ALPHA", "0.5"))
KR = float(os.environ.get("KR", "0.6"))
NUQ = np.geomspace(1e-11, float(os.environ.get("NUQMAX", "70")), NU)
LNU = np.log(NUQ)
WT = m.WT
_G = {}


def pool():
    return ProcessPoolExecutor(m.WORKERS, mp_context=mp.get_context("fork"))


def griglia_k(kf):
    k0 = float(os.environ.get("KMIN", "1e-5"))
    lo = np.geomspace(k0, min(KR, 0.9 * kf), NKT)
    return np.concatenate((kf - lo[::-1], [kf], kf + np.geomspace(k0, KR, NKT)))


def tab_w(tab, x):
    """D(k, i x) per x >= 0: (x.size, Nk).  Sotto WT[0]: parte reale verso D0, Im lineare.  Sopra: costante."""
    d0, d = tab["d0"], tab["d"]
    l = np.log(np.maximum(x, 1e-300))
    lw = np.log(WT)
    j = np.clip(np.searchsorted(lw, l) - 1, 0, lw.size - 2)
    t = np.clip((l - lw[j]) / (lw[j + 1] - lw[j]), 0.0, 1.0)[:, None]
    r = (1 - t) * d[j] + t * d[j + 1]
    low = x < WT[0]
    if low.any():
        f = (x[low] / WT[0])[:, None]
        r[low] = d0[None, :] + (d[0][None, :] - d0[None, :]) * f
    return r


def itp(kt, tab, x):
    j = np.clip(np.searchsorted(kt, x) - 1, 0, kt.size - 2)
    w = np.clip((x - kt[j]) / (kt[j + 1] - kt[j]), 0.0, 1.0)
    return (1 - w)[None, :] * tab[:, j] + w[None, :] * tab[:, j + 1]


def _cluster(c, n=None):
    g = np.geomspace(float(os.environ.get("DPI_KCMIN", "1e-8")), 0.5, n or NKC)     # nodi radiali di dPi attorno ai poli
    return np.concatenate((c - g, c + g, [c]))


def _nodi_w(O):
    e = np.geomspace(DPI_WMIN, float(os.environ.get("DPI_W", "50")), NWD)   # finestra di Pi con k - Pi locale; ad alta P R_dn(k, w) cambia ancora oltre w ~ 100
    if O == 0.0:
        return [-e[::-1], e]
    mm = np.geomspace(min(DPI_WMIN, 0.1 * O), 0.5 * O, max(20, NWD // 3))
    return [-e[::-1], np.unique(np.concatenate((mm, O - mm))), O + e]


def _dpi(a):
    """Pi con k - Pi locale, stessi nodi, a (Q, O)"""
    Q, O = a
    mu, md, tu, td = _G["mu"], _G["md"], _G["tu"], _G["td"]
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    th = [np.geomspace(1e-7, np.pi, NTHK), np.linspace(0, np.pi, NTHK // 2)]
    if Q > qff:
        h = np.arccos(np.clip((mu + Q * Q - md) / (2 * ku * Q), -1, 1))
        g = np.geomspace(1e-8, 0.5, NTHK // 2)
        th += [np.abs(h - g), h + g, [h]]
    th = np.unique(np.concatenate(th))
    th = th[(th >= 0) & (th <= np.pi)]
    base = np.concatenate((np.linspace(1e-3, 3.0, 50), np.geomspace(3.0, 60.0, 12)))
    tot = 0j
    for w in _nodi_w(O):
        nu = O - w
        d1 = tab_w(tu, np.abs(w))
        d1 = np.where(w[:, None] < 0, np.conj(d1), d1)
        d2 = tab_w(td, np.abs(nu))
        d2 = np.where(nu[:, None] < 0, np.conj(d2), d2)
        l1, l2 = d1[:, NKT][:, None], d2[:, NKT][:, None]
        f = np.empty((w.size, th.size), dtype=complex)
        for it, t in enumerate(th):
            c, s = np.cos(t), np.sin(t)
            lst = [base, _cluster(ku)]
            disc = md - (Q * s) ** 2
            if disc > 0:
                lst += [_cluster(r, NKC_DN) for r in (Q * c + np.sqrt(disc), Q * c - np.sqrt(disc)) if r > 1e-3]   # cerchio minoritario: polo largo (W_dn grande)
            k = np.unique(np.concatenate(lst))
            k = k[k > 0]
            p = np.sqrt(np.maximum(k * k - 2 * k * Q * c + Q * Q, 0.0))
            x1, x2 = k * k - mu, p * p - md
            a1 = 1j * w[:, None] - x1[None, :]
            a2 = 1j * nu[:, None] - x2[None, :]
            dif = 1.0 / ((a1 - itp(tu["k"], d1, k)) * (a2 - itp(td["k"], d2, p))) - 1.0 / ((a1 - l1) * (a2 - l2))
            # radiale: trapezi.  DPI_KQUAD=simpson NON usarlo: sui nodi misti (base lineare + grappoli log) la riga statica deriva (+1.5e-6 sul disco a .95
            # contro i trapezi con NKC 300, 10 nov).  I trapezi convergono come 1/NKC^2: NKC 90 e' a ~0.7e-6 dal limite sulla riga statica.
            f[:, it] = simpson(k[None, :] * dif, x=k, axis=1) if KSIMP else np.trapezoid(k[None, :] * dif, k, axis=1)
        tot += np.trapezoid(np.trapezoid(f, th, axis=1), w)
    return tot / (4 * np.pi ** 3)


def angolo(k, Qm, mu_p, kt, dnu, solo_dif=False):
    """A(Q, k, nu) su NUQ, per ogni Q della maglia: (Nq, NU).  Parte locale D_p(kF_p, nu) in forma chiusa, solo la differenza dovuta a k
    numerica sugli stessi nodi: con D senza k e' esatta qualunque siano i nodi."""
    pp = np.sqrt(mu_p)
    ic = int(np.argmin(np.abs(kt - pp)))
    dl = dnu[:, ic]
    out = np.empty((Qm.size, NU), dtype=complex)
    b = np.concatenate((np.linspace(0, np.pi, 40), np.geomspace(1e-7, np.pi, NA), np.pi - np.geomspace(1e-7, np.pi, NA // 2)))
    gg = np.geomspace(1e-9, 0.8, NA)
    ni = 1j * NUQ
    for i, Q in enumerate(Qm):
        z = ni - dl - (Q * Q + k * k - mu_p)
        chiusa = 1.0 / (z * np.sqrt(1 - (2 * Q * k / z) ** 2))
        cs = (Q * Q + k * k - pp * pp) / (2 * Q * k)
        th = b
        if abs(cs) < 1:
            h = np.arccos(cs)
            th = np.concatenate((b, np.abs(h - gg), h + gg, [h]))
        th = np.unique(th[(th >= 0) & (th <= np.pi)])
        p = np.sqrt(np.maximum(Q * Q + k * k - 2 * Q * k * np.cos(th), 0.0))
        x = (p * p - mu_p)[None, :]
        dif = 1.0 / (ni[:, None] - x - itp(kt, dnu, p)) - 1.0 / (ni[:, None] - x - dl[:, None])
        out[i] = np.trapezoid(dif, th, axis=1) / np.pi + (0.0 if solo_dif else chiusa)
    return out


def _sk(a):
    """Sigma(k, 0) e Sigma(k, iw) per un k"""
    k, mu_p, kt, dnu = a
    qm0, ginv, lx = _G["qm"], _G["ginv"], _G["lx"]
    # Celle in piu' attorno a Q = |k - kF_p| e k + kF_p, dove A(Q, k, nu) ha i punti di diramazione (larghi ~nu/2Qk).  La maglia comune e' fitta solo dove
    # cadono per k = kF (Q_FF e kF_up + kF_dn): per gli altri k Sigma(k) veniva male (W < 0 sparsi, n(k) negativa a k grande, 10 nov).
    # Gamma^-1 e' gia' lineare in ogni cella: spezzare le celle non cambia Gamma, migliora solo A.  SK_QREF = nodi per lato (0 = come prima).
    nref = int(os.environ.get("SK_QREF", "0"))
    if nref > 0:
        pp = np.sqrt(mu_p)
        gg = np.geomspace(float(os.environ.get("SK_QREF_MIN", "1e-7")), 0.3, nref)
        ex = np.concatenate([c + sg * gg for c in (abs(k - pp), k + pp) for sg in (-1.0, 1.0)] + [[abs(k - pp), k + pp]])
        qm = np.unique(np.concatenate((qm0, ex[(ex > qm0[0]) & (ex < qm0[-1])])))
        jq = np.clip(np.searchsorted(qm0, qm) - 1, 0, qm0.size - 2)
        tq = (qm - qm0[jq]) / (qm0[jq + 1] - qm0[jq])
    else:
        qm = qm0
    Qa, Qb = qm[:-1], qm[1:]
    Qm, dQ = 0.5 * (Qa + Qb), Qb - Qa
    A = angolo(k, Qm, mu_p, kt, dnu, solo_dif=True)     # in tabella solo la differenza dovuta a k; la forma chiusa si calcola a ogni nu, senza interpolare
    dl = dnu[:, int(np.argmin(np.abs(kt - np.sqrt(mu_p))))]
    Ek, qk = Qm * Qm + k * k - mu_p, 2 * Qm * k
    mq = _G.get("maschera_q", 1.0)     # maschera sulle celle in Q: solo per le prove (schede/segno_wup.py)
    if nref > 0 and np.ndim(mq) > 0:
        mq = mq[np.clip(np.searchsorted(qm0, Qm) - 1, 0, mq.size - 1)]
    fq = Qm / (2 * np.pi) * mq

    def cell(g):
        g0, g1 = g[:-1], g[1:]
        r = g1 / g0
        with np.errstate(all="ignore"):
            v = np.log(r) / (g1 - g0)
        return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (g0 + g1), v) * dQ

    # oltre l'ultima riga Gamma^-1 prosegue con il log del vuoto: Pi = cost - ln(a0 - iO) / 8 pi.  a0 > 0 anche a Q piccole, dove il taglio non serve
    # La soglia e' quella vestita: a w grande le linee sono spostate di R_up + R_dn (a 0.75 ~ 24), senza il riferimento e' sbagliato proprio dove serve.
    sh = float(_G["tu"]["d"][-1, NKT].real + _G["td"]["d"][-1, NKT].real) if "tu" in _G else 0.0
    a0 = np.maximum(qm0 * qm0 / 2 - (_G["mu"] + _G["md"]) + sh, float(os.environ.get("A0_MIN", "1.0")))
    ol = float(m.OMG[-1])

    # Fra le righe si interpola solo cio' che resta togliendo il log del vuoto, che si somma esatto a ogni O: per le Q grandi l'integrale in O deve
    # annullarsi per analiticita', e i nodi dell'interpolazione lineare lo rompono (t11).
    om_ = np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))
    if "h" not in _G or _G["h"].shape != ginv.shape or _G.get("h_di") is not ginv:
        _G["h"] = ginv + np.log(a0[:, None] - 1j * om_[None, :]) / (8 * np.pi)
        _G["h_di"] = ginv
    h = _G["h"]

    jc = int(np.searchsorted(om_, float(os.environ.get("G_OC", "1.0"))))   # sotto: Gamma^-1 interpolata direttamente, vicino al polo il log del vuoto sporcherebbe
    # G_OINT=pchip: fra le righe in O interpolazione monotona cubica in log O invece che lineare (prova, 10 nov)
    if os.environ.get("G_OINT", "lin") == "pchip" and _G.get("pc_di") is not ginv:
        _G["pc_lo"] = [PchipInterpolator(lx[:jc + 1], f(ginv[:, :jc + 1]), axis=1) for f in (np.real, np.imag)]
        _G["pc_hi"] = [PchipInterpolator(lx[jc:], f(h[:, jc:]), axis=1) for f in (np.real, np.imag)]
        _G["pc_di"] = ginv
    pc = os.environ.get("G_OINT", "lin") == "pchip"

    def gi(O):
        ao = abs(O)
        if pc and om_[0] < ao < ol:
            x = np.log(ao)
            if ao >= om_[jc]:
                r, i = _G["pc_hi"]
                g = r(x) + 1j * i(x) - np.log(a0 - 1j * ao) / (8 * np.pi)
            else:
                r, i = _G["pc_lo"]
                g = r(x) + 1j * i(x)
            if nref > 0:
                g = (1 - tq) * g[jq] + tq * g[jq + 1]
            return np.conj(g) if O < 0 else g
        if ao >= om_[jc]:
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
        if nref > 0:
            g = (1 - tq) * g[jq] + tq * g[jq + 1]
        return np.conj(g) if O < 0 else g

    def ang(nu):
        an = max(abs(nu), NUQ[0])
        x = np.log(an)
        j = int(np.clip(np.searchsorted(LNU, x) - 1, 0, NU - 2))
        t = min(max((x - LNU[j]) / (LNU[j + 1] - LNU[j]), 0.0), 1.0)
        z = 1j * an - ((1 - t) * dl[j] + t * dl[j + 1]) - Ek
        a_ = (1 - t) * A[:, j] + t * A[:, j + 1] + 1.0 / (z * np.sqrt(1 - (qk / z) ** 2))
        return np.conj(a_) if nu < 0 else a_

    def sig(w):
        e = np.geomspace(float(os.environ.get("SIG_EMIN", "1e-10")), float(os.environ.get("SIG_EMAX", "60")), int(os.environ.get("NSE", "70")))
        pan = [-e[::-1], (w + e) if w > 0 else e]
        if w > 0:
            mm = np.geomspace(1e-10, 0.5 * w, int(os.environ.get("NSM", "20")))
            pan.append(np.unique(np.concatenate((mm, w - mm))))
        tot = 0j
        for ns in pan:
            if DIFF and w > 0:   # Sigma(iw) - Sigma(0) = int dO A(i(O - w)) [Gamma(iO) - Gamma(i(O - w))]: la parte costante di Gamma si cancella nodo per nodo
                v = np.array([np.sum(fq * ang(O - w) * (cell(gi(O)) - cell(gi(O - w)))) for O in ns])
            else:
                v = np.array([np.sum(fq * ang(O - w) * cell(gi(O))) for O in ns])
            tot += simpson(v, x=ns) if SIMPSON else np.trapezoid(v, ns)
        return tot / (2 * np.pi)

    # SIG_DIFF=1: Sigma(iw) come Sigma(0) + integrale della differenza sugli stessi nodi.  Ad alta P |Gamma| ~ 500 e W ~ 1e-2: sottraendo due integrali
    # fatti su nodi diversi resta un errore ~ Gamma_0 * (errore di int A), che a .97 da' W_up < 0 a w > 3 e cambia raddoppiando NSE (10 nov)
    DIFF = os.environ.get("SIG_DIFF", "0") == "1"
    s0 = sig(0.0)
    return np.array([s0] + [(s0 if DIFF else 0.0) + sig(float(w)) for w in _G.get("wt_sigma", WT)])     # wt_sigma: solo per le prove (schede/conv_sigma.py)


def _pi(a):
    return m.pi_riga(a)


def passo(tu, td, P, pin, senza_k=False):
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    q = m.righe_q(mu, md)
    q = np.unique(q)
    _G.update(mu=mu, md=md, tu=tu, td=td)
    lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
    ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
    t0 = time.time()
    with pool() as ex:
        tab = np.array(list(ex.map(_pi, [(Q, O, lu, ld, mu, md) for Q in q for O in m.OMG], chunksize=4)), dtype=complex).reshape(q.size, m.OMG.size)
        t1 = time.time()
        if not senza_k:
            tab = tab + np.array(list(ex.map(_dpi, [(float(Q), float(O)) for Q in q for O in m.OMG], chunksize=4)), dtype=complex).reshape(q.size, m.OMG.size)
    t2 = time.time()
    amp = float(os.environ.get("RUMORE", "0"))
    if amp > 0:   # Prova: rumore fisso riga per riga sul disco, come nella tabella della pipeline (schede/peso_disco.py); si spegne oltre O ~ 1
        eps = amp * np.random.default_rng(int(os.environ.get("RUMORE_SEME", "1"))).standard_normal(q.size) * (q < 0.98 * qff)
        tab = tab + eps[:, None] * (1.0 / (1.0 + m.OMG ** 2))[None, :]
    qm = m.maglia_q(mu, md, q)
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    pff = float(PchipInterpolator(q, tab[:, 0].real)(qff))
    win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
    imax = np.flatnonzero(win)[int(np.argmax(p0[win]))]
    ref = float(p0[imax]) if pin == "max" else pff
    ginv = np.empty((qm.size, m.OMG.size), dtype=complex)
    # Fra le righe in Q, da O ~ 1 in su, si interpola solo cio' che resta togliendo il log del vuoto (stesso riferimento di _sk): le righe a Q grande sono rade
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
    _G.update(qm=qm, ginv=ginv - ref - m.DELTA, lx=np.log(np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))))
    out = {}
    for s, t, tp, mu_p in (("up", tu, td, md), ("dn", td, tu, mu)):
        dnu = tab_w(tp, NUQ)
        with pool() as ex:
            ss = np.array(list(ex.map(_sk, [(float(k), mu_p, tp["k"], dnu) for k in t["k"]], chunksize=1)))
        s00 = ss[NKT, 0]
        o = dict(k=t["k"], d0=ss[:, 0] - s00, d=(ss[:, 1:] - s00).T)
        o["taglio"] = float(np.mean(o["d"].imag > 0))                      # frazione di nodi (k, w) con W < 0 prima del taglio
        o["taglio_kf"] = float(WT[o["d"][:, NKT].imag > 0].max()) if np.any(o["d"][:, NKT].imag > 0) else 0.0
        o["grezza"] = o["d"]                                               # prima del taglio, per le prove
        o["d"] = o["d"].real + 1j * np.minimum(o["d"].imag, 0.0)
        out[s] = o
    info = dict(cupola=1e5 * (float(p0[imax]) - pff), xtop=float(qm[imax]) / qff, xs=qm / qff, p0=1e5 * (p0 - pff), tempi=(t1 - t0, t2 - t1, time.time() - t2))
    # g sulle griglie del ciclo, stessa definizione di modo_g: serve per vederne la deriva, il valore da dare e' quello di modo_g su griglie fini
    zero = (WT, 0 * WT + 1e-300, 0 * WT)
    fr = float(m.pi_riga((qff, 0.0, zero, zero, mu, md)).real)
    s0 = chi_libero(P) if P <= 0.8 else fr - np.log(2 * m.WMAX) / (8 * np.pi)
    info["g"] = g_di(ref + m.DELTA - fr + s0)
    return out["up"], out["dn"], info


def locale(kt, w, r):
    d = np.repeat((r - 1j * w)[:, None], kt.size, axis=1)
    return dict(k=kt, d0=np.zeros(kt.size, dtype=complex), d=d)


def d_of(P, tu, td):
    return m.d_of(P, np.maximum(-tu["d"][:, NKT].imag, 1e-300), np.maximum(-td["d"][:, NKT].imag, 1e-300))


def stampa(tag, P, tu, td, info):
    print(f"[{tag}] cupola {info['cupola']:.1f}e-5 a {info['xtop']:.4f} Q_FF, D {d_of(P, tu, td):.4f}, tempi Pi {info['tempi'][0]:.0f} dPi {info['tempi'][1]:.0f} Sigma {info['tempi'][2]:.0f} s", flush=True)


def righe_w(tu):
    sel = [i for i in range(WT.size) if 3e-6 < WT[i] < 0.3][:: max(1, WT.size // 8)]
    print("    W_up(k, w) / W_up(kF, w), w = " + " ".join(f"{WT[i]:8.0e}" for i in sel))
    for dk in (-5e-3, -1e-3, -3e-4, 3e-4, 1e-3, 5e-3):
        i = int(np.argmin(np.abs(tu["k"] - tu["k"][NKT] - dk)))
        print(f"      dk {tu['k'][i] - tu['k'][NKT]:+.1e}              " + " ".join(f"{tu['d'][j, i].imag / min(tu['d'][j, NKT].imag, -1e-300):8.2f}" for j in sel), flush=True)


def prova(P):
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    # 1) A numerica contro forma chiusa, D locale
    kt = griglia_k(kd)
    w0 = 0.2 * WT ** (2 / 3)
    t = locale(kt, w0, 0 * w0)
    dnu = tab_w(t, NUQ)
    Qs = np.array([0.5 * (ku - kd), ku - kd, 1.03 * (ku - kd), 1.0, ku + kd - 0.01])
    A = angolo(ku, Qs, md, kt, dnu)
    print("1) A numerica / forma chiusa (righe Q, colonne nu = 1e-6, 1e-3, 1)")
    for i, Q in enumerate(Qs):
        v = []
        for nu in (1e-6, 1e-3, 1.0):
            j = int(np.argmin(np.abs(NUQ - nu)))
            wn = float(np.interp(NUQ[j], WT, w0))
            z = 1j * (NUQ[j] + wn) - (Q * Q + ku * ku - md)
            v.append(A[i, j] / (1 / (z * np.sqrt(1 - (2 * Q * ku / z) ** 2))))
        print(f"   Q {Q:.4f}: " + " ".join(f"{a.real:+.3f}{a.imag:+.3f}j" for a in v))
    # 2) Eq. 52: W = 0 nella bolla, a kF
    zu, zd = locale(griglia_k(ku), 0 * WT + 1e-300, 0 * WT), locale(griglia_k(kd), 0 * WT + 1e-300, 0 * WT)
    ou, od, info = passo(zu, zd, P, "qff", senza_k=True)
    g = m.gamma_msct(P)
    print(f"2) W=0 in bolla: W_up(kF)/w^(2/3), attesa {g:.4f}: " + " ".join(f"{WT[i]:.0e}:{-ou['d'][i, NKT].imag / WT[i] ** (2 / 3):.3f}" for i in range(0, WT.size, max(1, WT.size // 7))), f"tempi {info['tempi']}", flush=True)
    righe_w(ou)


def chi_libero(P):
    """Bolla libera a Q_FF con sottrazione del vuoto a E_B = 1, forma chiusa radiale (P <= 0.8): lo shift della pipeline a Sigma = 0."""
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    Q = ku - kd
    b = Q * Q / 2 - 2
    th = np.unique(np.concatenate((np.geomspace(1e-10, np.pi, 60000), np.linspace(0, np.pi, 6001))))
    c, s = np.cos(th), np.sin(th)
    ru = -Q / 2 * c + np.sqrt(np.maximum(ku * ku - (Q / 2 * s) ** 2, 0.0))
    rd = Q / 2 * c + np.sqrt(np.maximum(kd * kd - (Q / 2 * s) ** 2, 0.0))      # a P = 0.8 esatto Q/2 = kd: l'arrotondamento dava nan
    y = np.log(abs(b)) - np.log(np.maximum(np.abs(2 * ru * ru + b), 1e-300)) - np.log(np.maximum(np.abs(2 * rd * rd + b), 1e-300))
    return float(np.trapezoid(y, th)) / np.pi / (8 * np.pi)


def g_di(shift):
    return -4 * np.pi * shift - 0.5 * np.log(2.0)


def modo_g(P, f):
    """g assoluto dello stato salvato: Pi(Q,0) con la stessa finestra in w, ancorata alla bolla libera esatta a Q_FF."""
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    z = np.load(f)
    if "du" in z.files:
        tu = dict(k=z["ku"], d=z["du"], d0=z["d0u"])
        td = dict(k=z["kd"], d=z["dd"], d0=z["d0d"])
    else:
        fi = lambda w, r: (np.exp(np.interp(np.log(WT), np.log(z["wt"]), np.log(w))), np.interp(np.log(WT), np.log(z["wt"]), r))
        tu, td = locale(griglia_k(ku), *fi(z["wu"], z["ru"])), locale(griglia_k(kd), *fi(z["wd"], z["rd"]))
    _G.update(mu=mu, md=md, tu=tu, td=td)
    q = m.righe_q(mu, md)
    q = np.unique(np.concatenate((q[q < 1.11 * qff], [qff])))
    lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
    ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
    with pool() as ex:
        loc = np.array(list(ex.map(_pi, [(Q, 0.0, lu, ld, mu, md) for Q in q], chunksize=1)), dtype=complex).real
        dp = np.array(list(ex.map(_dpi, [(float(Q), 0.0) for Q in q], chunksize=1)), dtype=complex).real if "du" in z.files else 0 * loc
    zero = (WT, 0 * WT + 1e-300, 0 * WT)
    fr = float(m.pi_riga((qff, 0.0, zero, zero, mu, md)).real)
    s0 = chi_libero(P) if P <= 0.8 else fr - np.log(2 * m.WMAX) / (8 * np.pi)   # sopra 0.8 la forma chiusa non vale: ancora C = ln(2W)/8pi
    tot = loc + dp - fr + s0
    i = int(np.argmax(tot))
    iff = int(np.argmin(np.abs(q - qff)))
    d = m.DELTA    # Gamma^-1(pin, 0) = -delta: la costante della linea e' Pi(pin) + delta
    print(f"P {P}: libero shift {s0:+.6f} g {g_di(s0):+.4f} | stato: pin max Q/Q_FF {q[i] / qff:.4f} shift {tot[i]:+.6f} g {g_di(tot[i] + d):+.4f} | a Q_FF shift {tot[iff]:+.6f} g {g_di(tot[iff] + d):+.4f} | parte da k {dp[i]:+.6f}", flush=True)
    for a, b, c in zip(q / qff, 1e5 * (tot - tot[iff]), dp * 1e5):
        print(f"   Q/Q_FF {a:.4f}  Pi - Pi(Q_FF) {b:+9.1f}e-5   di cui da k {c:+9.1f}e-5")


def dos_iw(t, mu):
    """n(w) = -(1/pi) int d eps Im G(k, iw) / libero, media di Poisson di N(nu)/N0 su |nu| ~ w.  Sigma locale da' 1 esatto."""
    x = t["k"] ** 2 - mu
    s = np.arcsinh(x / 1e-8)
    sf = np.linspace(s[0], s[-1], 8001)
    xf = 1e-8 * np.sinh(sf)
    n = np.empty(WT.size)
    for j, w in enumerate(WT):
        R, W = np.interp(sf, s, t["d"][j].real), np.interp(sf, s, -t["d"][j].imag)
        a, e = w + W, xf + R
        I = np.trapezoid(a / (e * e + a * a), xf)
        lo = np.arctan(e[0] / a[0]) - np.arctan((-mu + R[0]) / a[0])
        hi = 0.5 * np.pi - np.arctan(e[-1] / a[-1])
        n[j] = (I + lo + hi) / (0.5 * np.pi + np.arctan(mu / w))
    return n


def stampa_dos(P, tu, td):
    mu, md = 1 + P, 1 - P
    nu, nd = dos_iw(tu, mu), dos_iw(td, md)
    lw = np.log(WT)
    der = lambda y: np.gradient(np.log(np.maximum(y, 1e-300)), lw)
    au, ad = der(-tu["d"][:, NKT].imag), der(-td["d"][:, NKT].imag)
    bu, bd = der(nu), der(nd)
    print("     w       n_up   pend    n_dn   pend  | alfa W_up  alfa W_dn   (pend = dln n/dln w: 1/3 se N ~ w^(1/3), 0 se N resta finita)")
    for j in range(WT.size):
        print(f"  {WT[j]:8.1e} {nu[j]:7.3f} {bu[j]:6.2f}  {nd[j]:7.3f} {bd[j]:6.2f}  | {au[j]:8.2f} {ad[j]:9.2f}", flush=True)


def modo_dos(P, f):
    z = np.load(f)
    stampa_dos(P, dict(k=z["ku"], d=z["du"], d0=z["d0u"]), dict(k=z["kd"], d=z["dd"], d0=z["d0d"]))


def modo_msct(P):
    """Un passo a bolla senza Sigma e pin a Q_FF: la Sigma(k, iw) della MSCT."""
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    zu, zd = locale(griglia_k(ku), 0 * WT + 1e-300, 0 * WT), locale(griglia_k(kd), 0 * WT + 1e-300, 0 * WT)
    ou, od, info = passo(zu, zd, P, "qff", senza_k=True)
    stampa_dos(P, ou, od)


def modo_passo_dos(P, f, pin):
    """Un passo da uno stato a Sigma locale di mini_sct: Sigma(k, iw) in uscita e sua n(iw), col pin scelto."""
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    z = np.load(f)
    fi = lambda w, r: (np.exp(np.interp(np.log(WT), np.log(z["wt"]), np.log(w))), np.interp(np.log(WT), np.log(z["wt"]), r))
    tu, td = locale(griglia_k(ku), *fi(z["wu"], z["ru"])), locale(griglia_k(kd), *fi(z["wd"], z["rd"]))
    ou, od, info = passo(tu, td, P, pin, senza_k=True)
    print(f"pin {pin}: massimo a {info['xtop']:.4f} Q_FF, cupola {info['cupola']:.1f}e-5")
    stampa_dos(P, ou, od)


def riporta(wt, kt, d, d0, kf):
    """Stato salvato sulle griglie correnti: lineare in k, lineare in ln w; oltre i bordi vale il primo o l'ultimo valore."""
    k = griglia_k(kf)
    if wt.size == WT.size and kt.size == k.size and np.allclose(wt, WT) and np.allclose(kt, k):
        return dict(k=kt, d=d, d0=d0)
    lw, l = np.log(wt), np.log(WT)
    j = np.clip(np.searchsorted(lw, l) - 1, 0, lw.size - 2)
    t = np.clip((l - lw[j]) / (lw[j + 1] - lw[j]), 0.0, 1.0)[:, None]
    dw = (1 - t) * d[j] + t * d[j + 1]
    print(f"stato riportato: k fino a {kt[-1]:.2f} -> {k[-1]:.2f}, w fino a {wt[-1]:.0f} -> {WT[-1]:.0f}", flush=True)
    return dict(k=k, d=itp(kt, dw, k), d0=itp(kt, d0[None, :], k)[0])


def main():
    if sys.argv[1] == "passodos":
        modo_passo_dos(float(sys.argv[2]), sys.argv[3], sys.argv[4])
        return
    if sys.argv[1] == "dos":
        modo_dos(float(sys.argv[2]), sys.argv[3])
        return
    if sys.argv[1] == "msct":
        modo_msct(float(sys.argv[2]))
        return
    if sys.argv[1] == "prova":
        prova(float(sys.argv[2]))
        return
    if sys.argv[1] == "g":
        modo_g(float(sys.argv[2]), sys.argv[3])
        return
    P, pin, n, tag = float(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    os.makedirs(m.OUT, exist_ok=True)
    if len(sys.argv) > 5 and os.path.exists(sys.argv[5]) and "wu" in np.load(sys.argv[5]).files:
        z = np.load(sys.argv[5])
        f = lambda w, r: (np.exp(np.interp(np.log(WT), np.log(z["wt"]), np.log(w))), np.interp(np.log(WT), np.log(z["wt"]), r))
        wu, ru = f(z["wu"], z["ru"])
        wd, rd = f(z["wd"], z["rd"])
    else:
        wu = wd = float(os.environ.get("SEME_F", "1")) * m.gamma_msct(P) * WT ** (2 / 3)
        if os.environ.get("SEME_ETA"):                                   # Lorentziane a larghezza costante, niente storia e niente picchi tagliati
            wu = wd = float(os.environ["SEME_ETA"]) * np.ones(WT.size)
        ru = rd = 0 * WT
    tu, td = locale(griglia_k(ku), wu, ru), locale(griglia_k(kd), wd, rd)
    if len(sys.argv) > 5 and os.path.exists(sys.argv[5]) and "du" in np.load(sys.argv[5]).files:   # ripresa da uno stato SK
        z = np.load(sys.argv[5])
        tu, td = riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku), riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
        print(f"ripresa da {sys.argv[5]}", flush=True)
    tol = float(os.environ.get("STOP_TOL", "0"))
    tol_g = float(os.environ.get("STOP_G", "0"))     # oltre a D, anche g deve muoversi meno di cosi' a iterazione
    g_prima = None
    aa = None
    if int(os.environ.get("AA_M", "0")) > 0:          # miscela di Anderson (anderson.py); 0 = miscela lineare con ALPHA, come prima
        from anderson import Anderson
        aa = Anderson(int(os.environ["AA_M"]), ALPHA)
    for it in range(1, n + 1):
        ou, od, info = passo(tu, td, P, pin)
        stampa(f"{tag} it{it}", P, tu, td, info)
        dentro, fuori = d_of(P, tu, td), d_of(P, ou, od)
        print(f"    uscita D {fuori:.4f}", flush=True)
        print(f"    g ciclo {info['g']:+.5f}" + (f" passo {info['g'] - g_prima:+.5f}" if g_prima is not None else ""), flush=True)
        g_fermo = tol_g <= 0 or (g_prima is not None and abs(info["g"] - g_prima) < tol_g)
        g_prima = info["g"]
        sel = [int(np.argmin(np.abs(WT - x))) for x in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)]
        print("    W_up(kF) ingresso/uscita a w = 1e-6..1e-2: " + " ".join(f"{-tu['d'][j, NKT].imag:.2e}/{-ou['d'][j, NKT].imag:.2e}" for j in sel), flush=True)
        print(f"    W<0 tagliata: frazione nodi up {ou['taglio']:.3f} dn {od['taglio']:.3f}; a kF fino a w = up {ou['taglio_kf']:.1e} dn {od['taglio_kf']:.1e}", flush=True)
        righe_w(ou)
        if aa is None:
            for t, o in ((tu, ou), (td, od)):
                t["d"] = (1 - ALPHA) * t["d"] + ALPHA * o["d"]
                t["d0"] = (1 - ALPHA) * t["d0"] + ALPHA * o["d0"]
        else:
            # Anderson sul vettore (D, D0) delle due specie, parte reale e immaginaria; poi di nuovo W >= 0
            vec = lambda a, b: np.concatenate([np.concatenate((v.real.ravel(), v.imag.ravel())) for v in (a["d"], a["d0"], b["d"], b["d0"])])
            nuovo = aa.passo(vec(tu, td), vec(ou, od))
            i = 0
            for t in (tu, td):
                for key in ("d", "d0"):
                    n_ = t[key].size
                    v = nuovo[i:i + n_].reshape(t[key].shape) + 1j * nuovo[i + n_:i + 2 * n_].reshape(t[key].shape)
                    t[key] = v.real + 1j * np.minimum(v.imag, 0.0) if key == "d" else v
                    i += 2 * n_
            print(f"    Anderson: {aa.ultimo}", flush=True)
        np.savez(f"{m.OUT}/{tag}.npz", wt=WT, ku=tu["k"], kd=td["k"], du=tu["d"], dd=td["d"], d0u=tu["d0"], d0d=td["d0"], xs=info["xs"], p0=info["p0"], cupola=info["cupola"], xtop=info["xtop"], k=it)
        if tol > 0 and abs(fuori - dentro) < tol * dentro and g_fermo:
            print(f"    convergenza: |D uscita - D ingresso| < {tol} D a it{it}", flush=True)
            break


if __name__ == "__main__":
    main()
