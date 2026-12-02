#!/usr/bin/env python3
"""Ciclo SCT in 3D, Matsubara T = 0, e = k^2 (m = 1/2), Sigma(iw) a kF (senza k).  kF_s = sqrt(mu_s), x = (mu_up - mu_dn)/(mu_up + mu_dn) con mu_up + mu_dn = 2.
Gamma^-1(Q, iO) = chi_sub(Q, iO) + 1/(8 pi a);  critico: chi_sub(Q*, 0) = -1/(8 pi a) - delta.  Sigma_s(iw) = int Q^2 dQ/(2 pi^2) int dO/2pi Gamma(Q, iO) A(Q, ks, O - w).
Uso: ciclo_3d.py x N TAG [FATTORE_W]  ;  FATTORE_W = 0 nella bolla da' MSCT."""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import PchipInterpolator

WORKERS = int(os.environ.get("WORKERS", "8"))
DELTA = float(os.environ.get("DELTA", "1e-6"))
NOMG = int(os.environ.get("NOMG", "30"))
NWT = int(os.environ.get("NWT", "28"))
NW = int(os.environ.get("NW", "1600"))
ALPHA = float(os.environ.get("ALPHA", "0.5"))
WMAX = 4000.0
OMG = np.concatenate(([0.0], np.geomspace(1e-7, 200.0, NOMG)))
WT = np.geomspace(1e-7, 30.0, NWT)
SQ = 1.0 / (2 * np.sqrt(2) * np.pi ** 2)      # chi_win = chi_sub + SQ sqrt(WMAX) + ...


def s_(z):
    s = np.sqrt(z + 0j)
    return np.where(s.imag < 0, -s, s)


def B(z1, z2, Q):
    a = s_(z1) + s_(z2)
    return 1j / (8 * np.pi * Q) * np.log((a + Q) / (a - Q))


class F:
    def __init__(s, wt, w, r):
        s.lw, s.lv, s.r = np.log(WT), np.log(np.maximum(w, 1e-300)), r
        s.a0 = np.clip((s.lv[1] - s.lv[0]) / (s.lw[1] - s.lw[0]), 0.2, 2.0)
        s.a1 = np.clip((s.lv[-1] - s.lv[-3]) / (s.lw[-1] - s.lw[-3]), 0.0, 1.0)

    def W(s, x):
        l = np.log(np.maximum(x, 1e-300))
        y = np.interp(l, s.lw, s.lv)
        y = np.where(l < s.lw[0], s.lv[0] + s.a0 * (l - s.lw[0]), y)
        y = np.where(l > s.lw[-1], s.lv[-1] + s.a1 * (l - s.lw[-1]), y)
        return np.exp(y)

    def R(s, x):
        return np.interp(np.log(np.maximum(x, 1e-300)), s.lw, s.r, left=0.0, right=s.r[-1])


def nodi(O):
    e = np.geomspace(1e-11, WMAX, NW)
    if O == 0.0:
        return [-e[::-1], e]
    m = np.geomspace(1e-11, 0.5 * O, max(60, NW // 4))
    return [-e[::-1], np.unique(np.concatenate((m, O - m))), O + e]


def pi_riga(a):
    Q, O, tu, td, mu, md = a
    fu, fd = F(*tu), F(*td)
    tot = 0j
    for w in nodi(O):
        nu = O - w
        au, an = np.abs(w), np.abs(nu)
        z1 = mu - fu.R(au) + 1j * np.sign(w) * (au + fu.W(au))
        z2 = md - fd.R(an) + 1j * np.sign(nu) * (an + fd.W(an))
        tot += np.trapezoid(B(z1, z2, Q), w)
    return tot / (2 * np.pi)


def righe(mu, md):
    ku, kd = np.sqrt(mu), np.sqrt(md)
    dk = ku - kd
    x = np.concatenate((np.arange(0.86, 1.30, float(os.environ.get("PASSOQ", "0.01"))), 1 + np.geomspace(1e-4, 0.3, 14), 1 - np.geomspace(1e-4, 0.2, 10), [1.0]))
    return np.unique(np.concatenate((x * dk, np.linspace(0.05 * dk, 0.8 * dk, 6), np.linspace(1.35 * dk, ku + kd - 0.02, 12), ku + kd + np.array([-0.01, 0.0, 0.01, 0.1]), np.geomspace(ku + kd + 0.4, 24.0, 14))))


def _sw(a):
    ks, mp, fp, qm, ginv, lx, w, shr = a
    fo = F(*fp)
    Qa, Qb = qm[:-1], qm[1:]
    Qm, dQ = 0.5 * (Qa + Qb), Qb - Qa

    def cell(g):
        g0, g1 = g[:-1], g[1:]
        r = g1 / g0
        with np.errstate(all="ignore"):
            v = np.log(r) / (g1 - g0)
        return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (g0 + g1), v) * dQ

    # Gamma^-1 oltre l'ultima riga prosegue con la radice del vuoto, Pi = cost - sqrt(a0 - iO) / (8 sqrt2 pi); da O ~ 1 in su si interpola solo cio' che resta
    # togliendola: per le Q grandi l'integrale in O deve annullarsi per analiticita' e i nodi dell'interpolazione lo rompono (t11 in audit_sct.py per il 2D).
    a0 = np.maximum(qm * qm / 2 - (ks * ks + mp) + shr, 1.0)    # soglia vestita: R_up + R_dn a w grande
    ol = float(OMG[-1])
    om_ = np.concatenate(([0.01 * OMG[1]], OMG[1:]))
    cs = 8 * np.sqrt(2) * np.pi
    h = ginv + np.sqrt(a0[:, None] - 1j * om_[None, :]) / cs
    jc = int(np.searchsorted(om_, 1.0))

    def gi(O):
        ao = abs(O)
        if ao >= om_[jc]:
            if ao >= ol:
                hh = h[:, -1]
            else:
                x = np.log(ao)
                j = int(np.clip(np.searchsorted(lx, x) - 1, jc, lx.size - 2))
                t = min(max((x - lx[j]) / (lx[j + 1] - lx[j]), 0.0), 1.0)
                hh = (1 - t) * h[:, j] + t * h[:, j + 1]
            g = hh - np.sqrt(a0 - 1j * ao) / cs
        else:
            x = np.log(max(ao, om_[0]))
            j = int(np.clip(np.searchsorted(lx, x) - 1, 0, lx.size - 2))
            t = min(max((x - lx[j]) / (lx[j + 1] - lx[j]), 0.0), 1.0)
            g = (1 - t) * ginv[:, j] + t * ginv[:, j + 1]
        return np.conj(g) if O < 0 else g

    def val(O):
        nu = O - w
        an = abs(nu)
        z = 1j * np.sign(nu) * (an + float(fo.W(np.array([an]))[0])) - float(fo.R(np.array([an]))[0]) - (Qm * Qm + ks * ks - mp)
        A = np.log((z + 2 * Qm * ks) / (z - 2 * Qm * ks)) / (4 * Qm * ks)
        return np.sum(Qm * Qm / (2 * np.pi ** 2) * A * cell(gi(O)))

    e = np.geomspace(1e-10, float(os.environ.get("SIG_EMAX", "1e8")), int(os.environ.get("NSE", "130")))
    pan = [-e[::-1], (w + e) if w > 0 else e]
    if w > 0:
        m = np.geomspace(1e-10, 0.5 * w, 70)
        pan.append(np.unique(np.concatenate((m, w - m))))
    return sum(simpson(np.array([val(O) for O in ns]), x=ns) for ns in pan) / (2 * np.pi)


def passo(ex, x, tu, td, fb=1.0):
    mu, md = 1 + x, 1 - x
    ku, kd = np.sqrt(mu), np.sqrt(md)
    dk = ku - kd
    q = righe(mu, md)
    bu, bd = (WT, fb * tu[1] + 1e-300, fb * tu[2]), (WT, fb * td[1] + 1e-300, fb * td[2])
    tab = np.array(list(ex.map(pi_riga, [(Q, O, bu, bd, mu, md) for Q in q for O in OMG], chunksize=6))).reshape(q.size, OMG.size)
    qm = np.unique(np.concatenate((q, dk * (1 + np.geomspace(1e-5, 0.3, 200)), dk * (1 - np.geomspace(1e-5, 0.2, 120)), np.linspace(q[0], q[-1], 1400), np.linspace(q[0], 3.0, 1200), ku + kd + np.geomspace(1e-5, 0.2, 60), ku + kd - np.geomspace(1e-5, 0.2, 60))))
    qm = qm[(qm >= q[0]) & (qm <= q[-1])]
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    win = (qm > 0.5 * dk) & (qm < 2 * dk)
    i = np.flatnonzero(win)[int(np.argmax(p0[win]))]
    ref = float(p0[i])
    g = np.empty((qm.size, OMG.size), dtype=complex)
    for j in range(OMG.size):
        g[:, j] = PchipInterpolator(q, tab[:, j].real)(qm) + 1j * PchipInterpolator(q, tab[:, j].imag)(qm)
    g[:, 0] = g[:, 0].real + 1e-14j
    g = g - ref - DELTA
    lx = np.log(np.concatenate(([0.01 * OMG[1]], OMG[1:])))
    out = []
    for ks, mp, fp in ((ku, md, bd), (kd, mu, bu)):
        s = np.array(list(ex.map(_sw, [(ks, mp, fp, qm, g, lx, float(w), float(tu[2][-1] + td[2][-1])) for w in np.concatenate(([0.0], WT))], chunksize=2)))
        d = s[1:] - s[0]
        out.append((WT, np.maximum(-d.imag, 1e-300), d.real, float(s[0].real)))
    pdk = float(PchipInterpolator(q, tab[:, 0].real)(dk))
    kf = ((ku ** 3 + kd ** 3) / 2) ** (1 / 3)
    chi = ref + DELTA - SQ * np.sqrt(WMAX)
    pq0 = float(PchipInterpolator(q, tab[:, 0].real)(0.05 * dk))
    # il massimo di una Pchip cade sempre su un nodo: la posizione la do con una parabola sulle righe attorno al picco
    xq = q / dk
    v = (np.abs(xq - float(qm[i]) / dk) < 0.013)
    if np.count_nonzero(v) >= 3:
        c = np.polyfit(xq[v] - float(qm[i]) / dk, tab[v, 0].real, 2)
        xp = float(qm[i]) / dk - c[1] / (2 * c[0])
    else:
        xp = float(qm[i]) / dk
    return out[0], out[1], dict(dq0=1e5 * (ref - pq0), x=xp, cup=1e5 * (ref - pdk), chi=chi, g=-8 * np.pi * chi / kf, kf=kf, p=(ku ** 3 - kd ** 3) / (ku ** 3 + kd ** 3), q_kf=xp * dk / kf)


if __name__ == "__main__":
    x, n, tag = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    fb = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    w0 = 0.1 * WT ** 0.5
    tu, td = (WT, w0.copy(), 0 * WT), (WT, w0.copy(), 0 * WT)
    with ProcessPoolExecutor(WORKERS) as ex:
        for it in range(1, n + 1):
            t0 = time.time()
            ou, od, inf = passo(ex, x, tu, td, fb)
            a = np.gradient(np.log(ou[1]), np.log(WT))
            j = [int(np.argmin(np.abs(WT - v))) for v in (1e-5, 1e-3, 1e-1)]
            jh = [int(np.argmin(np.abs(WT - v))) for v in (1.0, 5.0, 30.0)]
            print(f"[{tag} it{it}] x {x:.3f} p {inf['p']:.4f}: Q*/dk {inf['x']:.4f} Q*/kF {inf['q_kf']:.4f} cupola {inf['cup']:.1f}e-5 Pi(Q*)-Pi(.05dk) {inf['dq0']:+.1f}e-5 1/(kF a) {inf['g']:+.4f} s0 {ou[3]:+.3f} {od[3]:+.3f} | W_up {ou[1][j[0]]:.2e} {ou[1][j[1]]:.2e} {ou[1][j[2]]:.2e} alfa {a[j[0]]:.2f} {a[j[1]]:.2f} {a[j[2]]:.2f} | W_up(1,5,30) {ou[1][jh[0]]:.3f} {ou[1][jh[1]]:.3f} {ou[1][jh[2]]:.3f} R_dn(30) {od[2][jh[2]]:.2f} | {time.time() - t0:.0f} s", flush=True)
            tu = (WT, np.exp((1 - ALPHA) * np.log(tu[1]) + ALPHA * np.log(ou[1])), (1 - ALPHA) * tu[2] + ALPHA * ou[2])
            td = (WT, np.exp((1 - ALPHA) * np.log(td[1]) + ALPHA * np.log(od[1])), (1 - ALPHA) * td[2] + ALPHA * od[2])
