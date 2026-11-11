#!/usr/bin/env python3
"""Ciclo SCT minimo e indipendente dalla pipeline, in Matsubara a T = 0 (4 nov 2026).  Serve a decidere se la cupola oltre Q_FF
e' fisica della SCT o viene da un'autoconsistenza imperfetta della pipeline.
Approssimazione: autoenergia locale (dipende solo da w, valutata a kF), Luttinger imposto (kF = sqrt(mu)):
  G_s(k, iw)^-1 = i sgn(w) (|w| + W_s(|w|)) - (k^2 - mu_s + R_s(|w|))
  Pi(Q, iO) = int dw/2pi int d2k/(2pi)^2 G_up(k, iw) G_dn(Q-k, iO-iw)        integrale radiale analitico (radiale)
  Gamma^-1(Q, iO) = Pi(Q, iO) - Pi(Q_pin, 0) - delta
  Sigma_s(kF_s, iw) = int dO/2pi int Q dQ/2pi  Gamma(Q, iO) / [z sqrt(1 - (2 Q kF / z)^2)],  z = i nu~ - (Q^2 + kF^2 - mu_p + R_p),  nu = O - w
  W_s(w) = -Im[Sigma_s(iw) - Sigma_s(0)],  R_s(w) = Re[Sigma_s(iw) - Sigma_s(0)]
In Q: Gamma^-1 lineare a tratti su una maglia fitta, integrale di 1/Gamma^-1 sulla cella analitico, cosi' le risonanze strette in Q
sono integrate esattamente qualunque sia la maglia.
Calibrazione: con W = 0 nella bolla deve dare W = gamma |w|^(2/3), Eq. 52 di arXiv:2607.28335.
Uso (radice di SLIM):
  python3 test/integration_audit/mini_sct.py calibra P
  python3 test/integration_audit/mini_sct.py passo P RUN:IT [qff|max]      un passo dalla W delle cube: confronto con la W della pipeline
  python3 test/integration_audit/mini_sct.py ciclo P qff|max N TAG [RUN:IT]  N iterazioni, partendo dalla formula MSCT o dalle cube"""
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator

from modello_cupola import radiale

DELTA = float(os.environ.get("DELTA", "1e-6"))
WORKERS = int(os.environ.get("WORKERS", "10"))
NTH = int(os.environ.get("NTH", "500"))
NW = int(os.environ.get("NW", "170"))
WMAX = float(os.environ.get("WMAX", "2000"))
OMG = np.concatenate(([0.0], np.geomspace(float(os.environ.get("OMG_MIN", "1e-7")), float(os.environ.get("OMG_MAX", "60")), int(os.environ.get("NOMG", "34")))))   # righe di Gamma in |Omega|
WT = np.geomspace(float(os.environ.get("WT_MIN", "1e-7")), float(os.environ.get("WT_MAX", "10")), int(os.environ.get("NWT", "33")))                             # w dove si valuta Sigma
ALPHA = float(os.environ.get("ALPHA", "0.5"))
OUT = "out/report_20261103/mini_sct"


class Fn:
    """W(w) e R(w) da una tabella in w: log-log per W con pendenze costanti fuori tabella, lin-log per R."""

    def __init__(self, wt, w, r):
        self.lw, self.lv, self.r, self.wt = np.log(wt), np.log(np.maximum(w, 1e-300)), r, wt
        self.zero = not np.any(w > 0)
        self.a0 = np.clip((self.lv[1] - self.lv[0]) / (self.lw[1] - self.lw[0]), 0.2, 2.0)
        self.a1 = np.clip((self.lv[-1] - self.lv[-3]) / (self.lw[-1] - self.lw[-3]), 0.0, 1.0)

    def W(self, x):
        if self.zero:
            return np.zeros_like(x)
        l = np.log(np.maximum(x, 1e-300))
        y = np.interp(l, self.lw, self.lv)
        y = np.where(l < self.lw[0], self.lv[0] + self.a0 * (l - self.lw[0]), y)
        y = np.where(l > self.lw[-1], self.lv[-1] + self.a1 * (l - self.lw[-1]), y)
        return np.exp(y)

    def R(self, x):
        l = np.log(np.maximum(x, 1e-300))
        return np.interp(l, self.lw, self.r, left=0.0, right=self.r[-1])


def nodi_w(O):
    e = np.geomspace(1e-11, WMAX, NW)
    if O == 0.0:
        return [(np.concatenate((-e[::-1], [-1e-12])),), (np.concatenate(([1e-12], e)),)]
    m = np.geomspace(1e-11, 0.5 * O, max(40, NW // 3))
    return [(-e[::-1],), (np.unique(np.concatenate((m, O - m))),), (O + e,)]


def nodi_th(Q, mu, md):
    th = np.concatenate((np.geomspace(1e-7, np.pi, NTH), np.linspace(0, np.pi, NTH // 2)))
    qff = np.sqrt(mu) - np.sqrt(md)
    if abs(Q - qff) > 1e-12 and Q > qff:
        h = np.arccos(np.clip((mu + Q * Q - md) / (2 * np.sqrt(mu) * Q), -1, 1))
        g = np.geomspace(1e-8, 0.5, NTH // 3)
        th = np.concatenate((th, np.abs(h - g), h + g, [h]))
    return np.unique(th[(th >= 0) & (th <= np.pi)])


def pi_riga(arg):
    Q, O, tup, tdn, mu, md = arg
    fu, fd = Fn(*tup), Fn(*tdn)
    th = nodi_th(Q, mu, md)
    c = np.cos(th)
    tot = 0j
    for (w,) in nodi_w(O):
        au = np.abs(w)
        a = np.sign(w) * (au + fu.W(au))
        nu = O - w
        an = np.abs(nu)
        b = -np.sign(nu) * (an + fd.W(an))            # G2 = 1 / (i nu~ - xi2): radiale vuole +i b con b = -nu~
        mw, dw = mu - fu.R(au), md - fd.R(an)
        out = np.empty((w.size, th.size), dtype=complex)
        for i in range(0, th.size, 200):
            out[:, i:i + 200] = radiale(a[:, None], b[:, None], Q, c[i:i + 200][None, :], mw[:, None], dw[:, None])
        tot += np.trapezoid(np.trapezoid(out, th, axis=1), w)
    return tot / (4 * np.pi ** 3)


def righe_q(mu, md, pin_hint=None):
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    d = np.geomspace(float(os.environ.get("QD_MIN", "1e-4")), 0.35, int(os.environ.get("NQD", "15"))) * qff
    dome = qff * np.arange(1.005, 1.25, 0.01)
    base = np.concatenate((np.linspace(0.05 * qff, 0.6 * qff, 5), [qff], qff - d, qff + d, dome,
                           np.linspace(1.3 * qff, ku + kd - 0.05, 12), ku + kd + np.array([-0.03, -0.01, 0.0, 0.01, 0.03, 0.1, 0.3]),
                           np.geomspace(ku + kd + 0.6, float(os.environ.get("QMAX", "9")), int(os.environ.get("NQH", "8"))), [1e-3]))
    if int(os.environ.get("NQL", "0")) > 0:                       # righe a Q piccolo, dove ad alta P sta il massimo
        base = np.concatenate((base, np.geomspace(1e-3, 0.6 * qff, int(os.environ["NQL"]))))
    if os.environ.get("QPIN"):                                   # righe fitte attorno al massimo, per risolvere il picco di Gamma a delta piccolo
        g = np.geomspace(float(os.environ.get("QP_MIN", "1e-5")), 0.01, int(os.environ.get("NQP", "25")))
        c = float(os.environ["QPIN"])
        base = np.concatenate((base, qff * (c - g), qff * (c + g), [qff * c]))
    return np.unique(base[base > 0])


def tabella_pi(pool, q, tup, tdn, mu, md):
    args = [(Q, O, tup, tdn, mu, md) for Q in q for O in OMG]
    v = np.array(list(pool.map(pi_riga, args, chunksize=4)), dtype=complex)
    return v.reshape(q.size, OMG.size)


def maglia_q(mu, md, q):
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    g = np.geomspace(1e-7, 0.5 * qff, 260)
    e2 = np.geomspace(1e-6, 0.2, 80)
    m = np.concatenate((qff - g, qff + g, ku + kd - e2, ku + kd + e2, np.linspace(q[0], q[-1], 900), np.linspace(q[0], 2.5, 900), [qff, ku + kd]))
    return np.unique(m[(m >= q[0]) & (m <= q[-1])])


def gamma_inv(q, P_tab, qm, pin):
    """Gamma^-1 sulla maglia, per ogni riga in Omega; pin = 'qff' o 'max'; ritorna anche Q_pin, cupola e Pi(Q,0) sulla maglia."""
    p0 = PchipInterpolator(q, P_tab[:, 0].real)(qm)
    mu_ff = None
    return p0


def sigma_w(kf, mu_p, fp, qm, ginv, wts, grezza=False):
    """Sigma(kF, iw) - Sigma(kF, 0) per w in wts; ginv: (Nq, Nomg) complesso sulla maglia, a Omega >= 0."""
    Qa, Qb = qm[:-1], qm[1:]
    Qmid = 0.5 * (Qa + Qb)
    dQ = Qb - Qa
    lx = np.log(np.concatenate(([0.01 * OMG[1]], OMG[1:])))

    def cell(g):
        """int_cella dQ / Gamma^-1 con Gamma^-1 lineare: forma chiusa, per ogni cella Q"""
        g0, g1 = g[:-1], g[1:]
        r = g1 / g0
        small = np.abs(r - 1.0) < 1e-6
        with np.errstate(all="ignore"):
            val = np.log(r) / (g1 - g0)
        return np.where(small, 2.0 / (g0 + g1), val) * dQ

    # nodi in Omega > 0 dove Gamma^-1 e' tabellata fine: interpolazione complessa in log |O|
    def gi_at(O):
        x = np.log(np.maximum(np.abs(O), 0.01 * OMG[1]))
        j = np.clip(np.searchsorted(lx, x) - 1, 0, lx.size - 2)
        t = np.clip((x - lx[j]) / (lx[j + 1] - lx[j]), 0.0, 1.0)
        g = (1 - t) * ginv[:, j] + t * ginv[:, j + 1]
        return np.conj(g) if O < 0 else g

    def sig(w):
        e = np.geomspace(1e-10, 60.0, 90)
        panels = [-e[::-1], (w + e) if w > 0 else e]
        if w > 0:
            m = np.geomspace(1e-10, 0.5 * w, 28)
            panels.append(np.unique(np.concatenate((m, w - m))))
        tot = 0j
        for O_nodes in panels:
            vals = np.empty(O_nodes.size, dtype=complex)
            for io, O in enumerate(O_nodes):
                nu = O - w
                an = abs(nu)
                nt = np.sign(nu) * (an + float(fp.W(np.array(an))))
                rp = float(fp.R(np.array(an)))
                z = 1j * nt - (Qmid * Qmid + kf * kf - mu_p + rp)
                f = Qmid / (2 * np.pi) / (z * np.sqrt(1 - (2 * Qmid * kf / z) ** 2))
                vals[io] = np.sum(f * cell(gi_at(O)))
            tot += np.trapezoid(vals, O_nodes)
        return tot / (2 * np.pi)

    s0 = sig(0.0)
    if grezza:          # Sigma(k, 0) seguita da Sigma(k, iw): per chi deve confrontare k diversi (mini_k.py)
        return np.array([s0] + [sig(float(w)) for w in wts])
    return np.array([sig(float(w)) - s0 for w in wts])


def _sw(a):
    return sigma_w(*a[:5], np.array([a[5]]))[0]


def passo(pool, P, tup, tdn, pin):
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    q = righe_q(mu, md)
    tab = tabella_pi(pool, q, tup, tdn, mu, md)
    qm = maglia_q(mu, md, q)
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    pff = float(PchipInterpolator(q, tab[:, 0].real)(qff))
    win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
    imax = np.flatnonzero(win)[int(np.argmax(p0[win]))]
    ref = float(p0[imax]) if pin == "max" else pff
    qpin = float(qm[imax]) if pin == "max" else qff
    ginv = np.empty((qm.size, OMG.size), dtype=complex)
    for j in range(OMG.size):
        ginv[:, j] = PchipInterpolator(q, tab[:, j].real)(qm) + 1j * PchipInterpolator(q, tab[:, j].imag)(qm)
    ginv[:, 0] = ginv[:, 0].real + 1e-14j
    ginv = ginv - ref - DELTA
    fu, fd = Fn(*tup), Fn(*tdn)
    su = np.array(list(pool.map(_sw, [(ku, md, fd, qm, ginv, float(w)) for w in WT], chunksize=2)))
    sd = np.array(list(pool.map(_sw, [(kd, mu, fu, qm, ginv, float(w)) for w in WT], chunksize=2)))
    info = dict(qff=qff, cupola=1e5 * (float(p0[imax]) - pff), xtop=float(qm[imax]) / qff, qpin=qpin / qff,
                xs=qm / qff, p0=1e5 * (p0 - pff), slope_right=None)
    return (WT, np.maximum(-su.imag, 1e-300), su.real), (WT, np.maximum(-sd.imag, 1e-300), sd.real), info


def gamma_msct(P):
    return (1 / (np.sqrt(3) * 2 ** (1 / 3))) * (2 * P) ** (4 / 3) / np.sqrt(1 - P * P)


def d_of(P, wu, wd):
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    q = ku - kd
    wr = 0.01 * q * q * ku * kd / P
    return (float(np.exp(np.interp(np.log(wr), np.log(WT), np.log(wu)))) / (2 * ku) + float(np.exp(np.interp(np.log(wr), np.log(WT), np.log(wd)))) / (2 * kd)) / q


def stampa(tag, P, tu, td, info):
    sel = [i for i in range(WT.size) if i % 4 == 0]
    print(f"{tag}: cupola {info['cupola']:.1f}e-5 a {info['xtop']:.4f} Q_FF, pin {info['qpin']:.4f}, D {d_of(P, tu[1], td[1]):.4f}")
    print("    w    " + " ".join(f"{WT[i]:8.0e}" for i in sel))
    print("    W_up " + " ".join(f"{tu[1][i]:8.2e}" for i in sel))
    print("    W_dn " + " ".join(f"{td[1][i]:8.2e}" for i in sel))
    print("    R_up " + " ".join(f"{tu[2][i]:+8.1e}" for i in sel))
    print("    R_dn " + " ".join(f"{td[2][i]:+8.1e}" for i in sel), flush=True)


def da_cube(run, it, spin, kf):
    from modello_potenze import dalla_riga, OM
    c = np.load(glob.glob(f"{run}/iter{it:03d}/next_cubes/A_komega_spin{spin}_*.npz")[0], allow_pickle=True)
    g, r = dalla_riga(c, kf)
    return WT, np.maximum(np.exp(np.interp(np.log(WT), np.log(OM), np.log(np.maximum(g, 1e-300)))), 1e-300), np.interp(WT, OM, r)


def main():
    os.makedirs(OUT, exist_ok=True)
    modo, P = sys.argv[1], float(sys.argv[2])
    ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
    zero = (WT, np.zeros_like(WT), np.zeros_like(WT))
    with ProcessPoolExecutor(WORKERS) as pool:
        if modo == "calibra":
            t0 = time.time()
            tu, td, info = passo(pool, P, zero, zero, "qff")
            stampa(f"P={P} W=0 nella bolla", P, tu, td, info)
            g = gamma_msct(P)
            print(f"  tempo {time.time() - t0:.0f} s; attesa Eq. 52 gamma = {g:.4f}")
            print("    w        W_up/w^(2/3)  W_dn/w^(2/3)")
            for i in range(0, WT.size, 3):
                print(f"    {WT[i]:8.1e} {tu[1][i] / WT[i] ** (2 / 3):10.4f} {td[1][i] / WT[i] ** (2 / 3):10.4f}")
            x = np.array([0.98, 0.995, 1.005, 1.02, 1.05])
            print("  Pi(Q,0) - Pi(Q_FF) [1e-5] a " + " ".join(f"{a:.3f}:{np.interp(a, info['xs'], info['p0']):+.1f}" for a in x))
        elif modo == "passo":
            run, it = sys.argv[3].split(":")
            pin = sys.argv[4] if len(sys.argv) > 4 else "qff"
            cu, cd = da_cube(run, int(it), "up", ku), da_cube(run, int(it), "down", kd)
            tu, td, info = passo(pool, P, cu, cd, pin)
            stampa(f"{run} it{it} entrata (cube)", P, cu, cd, info)
            stampa(f"uscita mini, pin {pin}", P, tu, td, info)
        else:
            pin, n, tag = sys.argv[3], int(sys.argv[4]), sys.argv[5]
            if len(sys.argv) > 6:
                run, it = sys.argv[6].split(":")
                tu, td = da_cube(run, int(it), "up", ku), da_cube(run, int(it), "down", kd)
            else:
                g = gamma_msct(P) * WT ** (2 / 3)
                tu, td = (WT, g.copy(), 0 * WT), (WT, g.copy(), 0 * WT)
            for k in range(1, n + 1):
                t0 = time.time()
                nu, nd, info = passo(pool, P, tu, td, pin)
                stampa(f"[{tag}] it{k} ({time.time() - t0:.0f} s) ingresso", P, tu, td, info)
                mix = lambda a, b: (WT, np.exp((1 - ALPHA) * np.log(a[1]) + ALPHA * np.log(b[1])), (1 - ALPHA) * a[2] + ALPHA * b[2])
                print(f"    uscita D {d_of(P, nu[1], nd[1]):.4f}", flush=True)
                tu, td = mix(tu, nu), mix(td, nd)
                np.savez(f"{OUT}/{tag}.npz", wt=WT, wu=tu[1], ru=tu[2], wd=td[1], rd=td[2], xs=info["xs"], p0=info["p0"], cupola=info["cupola"], xtop=info["xtop"], k=k)


if __name__ == "__main__":
    main()
