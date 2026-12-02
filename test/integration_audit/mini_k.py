#!/usr/bin/env python3
"""La dipendenza di Sigma da k vicino a kF cambia la cupola? (4 nov 2026)  Dallo stato convergente di mini_sct.py (Sigma locale):
Gamma(Q, iO) dalla bolla locale col pin dello stato; Sigma_s(k, iw) vera su k fitti attorno a kF (integrale angolare analitico, partner
locale), senza interpolare fra righe rade; poi Pi(Q, 0) numerica con
  G_s(k, iw)^-1 = iw - (k^2 - mu_s) - D_s(k, iw),   D_s(k, iw) = Sigma_s(k, iw) - Sigma_s(kF, 0)
e, sulla stessa quadratura, con D_s(kF, iw) per tutti i k (locale).  E' un passo solo: Gamma resta quella locale.
Stampa Pi(Q) - Pi(Q_FF) [1e-5]: locale analitico (controllo della quadratura), locale numerico, con k; e W(k, w) / W(kF, w).
Uso (radice di SLIM): python3 test/integration_audit/mini_k.py P TAG  (TAG: file out/report_20261103/mini_sct/TAG.npz)
Env: XS = "0.98:1:1.01", WORKERS, NTHK, NWQ, NKC, NKT"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import PchipInterpolator

import mini_sct as m

NTHK = int(os.environ.get("NTHK", "160"))
NWQ = int(os.environ.get("NWQ", "110"))
NKC = int(os.environ.get("NKC", "45"))
NKT = int(os.environ.get("NKT", "26"))
XS = np.array([float(v) for v in os.environ.get("XS", "0.98:0.995:1:1.002:1.005:1.01:1.02:1.03:1.04:1.05:1.07:1.1:1.15").split(":")])
OM = np.geomspace(1e-10, m.WMAX, NWQ)
KMAX_D = 0.3


def _sk(a):
    k, mu_p, fp, qm, ginv = a
    return m.sigma_w(k, mu_p, fp, qm, ginv, m.WT, grezza=True)


def tabella_d(pool, kf, mu_p, fp, qm, ginv):
    """D(k, iw) su (OM, k): k fitti attorno a kF; sotto la prima WT: parte reale verso D(k, 0), Im lineare; sopra l'ultima: costante."""
    g = np.geomspace(1e-5, KMAX_D, NKT)
    ks = np.concatenate((kf - g[::-1], [kf], kf + g))
    tab = np.array(list(pool.map(_sk, [(float(k), mu_p, fp, qm, ginv) for k in ks], chunksize=1)))
    s0 = tab[NKT, 0]
    d0, dw = tab[:, 0] - s0, tab[:, 1:] - s0
    lw, lo = np.log(m.WT), np.log(np.clip(OM, m.WT[0], m.WT[-1]))
    d = np.empty((OM.size, ks.size), dtype=complex)
    for i in range(ks.size):
        d[:, i] = np.interp(lo, lw, dw[i].real) + 1j * np.interp(lo, lw, dw[i].imag)
        low = OM < m.WT[0]
        f = OM[low] / m.WT[0]
        d[low, i] = d0[i].real + (dw[i, 0].real - d0[i].real) * f + 1j * dw[i, 0].imag * f
    return ks, d, dw


def cluster(c):
    g = np.geomspace(1e-8, 0.5, NKC)
    return np.concatenate((c - g, c + g, [c]))


def pi_k(a):
    Q, mu, md, ku_t, du, kd_t, dd = a
    ku, kd = np.sqrt(mu), np.sqrt(md)
    iu, id_ = NKT, NKT
    th = m.nodi_th(Q, mu, md) if NTHK == m.NTH else None
    th = np.unique(np.concatenate((np.geomspace(1e-7, np.pi, NTHK), np.linspace(0, np.pi, NTHK // 2), _th_extra(Q, mu, md))))
    th = th[(th >= 0) & (th <= np.pi)]
    base = np.concatenate((np.linspace(1e-3, 3.0, 90), np.geomspace(3.0, 60.0, 30)))
    fk, fl = np.empty((OM.size, th.size)), np.empty((OM.size, th.size))
    du_loc, dd_loc = du[:, iu][:, None], dd[:, id_][:, None]
    for it, t in enumerate(th):
        c, s = np.cos(t), np.sin(t)
        cen = [cluster(ku)]
        disc = md - (Q * s) ** 2
        if disc > 0:
            for r in (Q * c + np.sqrt(disc), Q * c - np.sqrt(disc)):
                if r > 1e-3:
                    cen.append(cluster(r))
        k = np.unique(np.concatenate([base] + cen))
        k = k[k > 0]
        p = np.sqrt(np.maximum(k * k - 2 * k * Q * c + Q * Q, 0.0))
        xi1, xi2 = k * k - mu, p * p - md

        def itp(tab_k, tab, x):
            j = np.clip(np.searchsorted(tab_k, x) - 1, 0, tab_k.size - 2)
            w = np.clip((x - tab_k[j]) / (tab_k[j + 1] - tab_k[j]), 0.0, 1.0)
            return (1 - w)[None, :] * tab[:, j] + w[None, :] * tab[:, j + 1]

        d1, d2 = itp(ku_t, du, k), itp(kd_t, dd, p)
        o = OM[:, None]
        gk = k[None, :] / ((1j * o - xi1[None, :] - d1) * (-1j * o - xi2[None, :] - np.conj(d2)))
        gl = k[None, :] / ((1j * o - xi1[None, :] - du_loc) * (-1j * o - xi2[None, :] - np.conj(dd_loc)))
        fk[:, it] = np.trapezoid(gk.real, k, axis=1)
        fl[:, it] = np.trapezoid(gl.real, k, axis=1)
    return (np.trapezoid(np.trapezoid(fk, th, axis=1), OM) / (2 * np.pi ** 3), np.trapezoid(np.trapezoid(fl, th, axis=1), OM) / (2 * np.pi ** 3))


def _th_extra(Q, mu, md):
    qff = np.sqrt(mu) - np.sqrt(md)
    if Q <= qff:
        return np.empty(0)
    h = np.arccos(np.clip((mu + Q * Q - md) / (2 * np.sqrt(mu) * Q), -1, 1))
    g = np.geomspace(1e-8, 0.5, NTHK // 2)
    return np.concatenate((np.abs(h - g), h + g, [h]))


def main():
    P, tag = float(sys.argv[1]), sys.argv[2]
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    qff = ku - kd
    z = np.load(f"{m.OUT}/{tag}.npz")
    tup, tdn = (z["wt"], z["wu"], z["ru"]), (z["wt"], z["wd"], z["rd"])
    print(f"{tag}: stato a it{int(z['k'])}, cupola locale registrata {float(z['cupola']):.1f} a {float(z['xtop']):.4f}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(m.WORKERS) as pool:
        q = m.righe_q(mu, md)
        tab = m.tabella_pi(pool, q, tup, tdn, mu, md)
        qm = m.maglia_q(mu, md, q)
        p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
        win = (qm > 0.5 * qff) & (qm < 2 * qff)
        pff = float(PchipInterpolator(q, tab[:, 0].real)(qff))
        ref = float(np.max(p0[win])) if "max" in tag else pff
        ginv = np.empty((qm.size, m.OMG.size), dtype=complex)
        for j in range(m.OMG.size):
            ginv[:, j] = PchipInterpolator(q, tab[:, j].real)(qm) + 1j * PchipInterpolator(q, tab[:, j].imag)(qm)
        ginv[:, 0] = ginv[:, 0].real + 1e-14j
        ginv = ginv - ref - m.DELTA
        print(f"  Gamma pronta ({time.time() - t0:.0f} s), Q* = {float(qm[win][int(np.argmax(p0[win]))]) / qff:.4f}", flush=True)
        ku_t, du, dwu = tabella_d(pool, ku, md, m.Fn(*tdn), qm, ginv)
        kd_t, dd, dwd = tabella_d(pool, kd, mu, m.Fn(*tup), qm, ginv)
        print(f"  Sigma(k, iw) pronta ({time.time() - t0:.0f} s)", flush=True)
        sel = [i for i in range(m.WT.size) if 1e-6 < m.WT[i] < 0.3][::3]
        print("  W_up(k, w) / W_up(kF, w):   w = " + " ".join(f"{m.WT[i]:8.0e}" for i in sel))
        for dk in (-1e-2, -5e-3, -2e-3, -1e-3, -3e-4, 3e-4, 1e-3, 2e-3, 5e-3, 1e-2):
            i = int(np.argmin(np.abs(ku_t - (ku + dk))))
            print(f"    dk {ku_t[i] - ku:+.1e}                  " + " ".join(f"{dwu[i, j].imag / dwu[NKT, j].imag:8.2f}" for j in sel))
        print(f"  Re D_up(k, 0) a dk = -1e-2, +1e-2: {du[0, int(np.argmin(np.abs(ku_t - ku + 1e-2)))].real:+.2e} {du[0, int(np.argmin(np.abs(ku_t - ku - 1e-2)))].real:+.2e}", flush=True)
        args = [(x * qff, mu, md, ku_t, du, kd_t, dd) for x in XS]
        ris = list(pool.map(pi_k, args, chunksize=1))
        # controllo: stessa Sigma locale con l'integrale radiale analitico
        wu = np.maximum(-dwu[NKT].imag, 1e-300); ru = dwu[NKT].real
        wd = np.maximum(-dwd[NKT].imag, 1e-300); rd = dwd[NKT].real
        ana = list(pool.map(m.pi_riga, [(x * qff, 0.0, (m.WT, wu, ru), (m.WT, wd, rd), mu, md) for x in XS], chunksize=1))
    pk, pl = np.array([r[0] for r in ris]), np.array([r[1] for r in ris])
    pa = np.array(ana).real
    i0 = int(np.argmin(np.abs(XS - 1.0)))
    print(f"\n  Pi(Q) - Pi(Q_FF) [1e-5]  ({time.time() - t0:.0f} s)\n  Q/QFF            " + " ".join(f"{x:7.3f}" for x in XS))
    for nome, v in (("locale analitico", pa), ("locale numerico", pl), ("con k", pk)):
        r = 1e5 * (v - v[i0])
        print(f"  {nome:16s} " + " ".join(f"{a:7.1f}" for a in r) + f"   max {XS[int(np.argmax(r))]:.3f} {np.max(r):.1f}", flush=True)


if __name__ == "__main__":
    main()
