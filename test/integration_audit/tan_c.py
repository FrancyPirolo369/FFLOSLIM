#!/usr/bin/env python3
"""Contatto di Tan dalle coppie e densita' con la coda giusta, sugli stati del ciclo sct_poli (11 nov 2026).

A k grande, al primo ordine in Sigma e con il partner solo particella,
    n_s(k) = -int dO/2pi int d2Q/(2pi)^2 Gamma(Q, iO) < 1 / (iO - E_s(k) - E_sb(|Q - k|))^2 >_theta ,   E_s(p) = p^2 - kF_s^2 + D0_s(p)
con Q < QC (le coppie occupate stanno a Q piccolo).  Il pezzo di Sigma dal mare di Fermi del partner (grande, ma che in esatto non da'
occupazione) qui non entra per costruzione: la strada Sigma -> G -> n(k) invece lo deve cancellare e a k grande non ci riesce (gobbo del
minoritario, pesato da n_up).  Prova sullo stato .75: R(k) = n(k)(k^2 + a0/2)^2 = 2.41 piatto da k 8 a 20, identico per le due specie.
Densita': n(k) dalla G dello stato fino a k_c, oltre C/(k^2 + a0/2)^2 con C dalle coppie.
Uso (da X_FFLO_SLIM): python3 test/integration_audit/tan_c.py M0.75poliKL [...]   (env della griglia del run: KR NKT WT_MAX NWT QMAX NQH
NQL OMG_MAX NOMG, POLI_PASSO_O=1; tabella della bolla in cache out/report_20261110/tab_<tag>.npz)"""
import os, sys
for k_, v_ in (("KR", "32"), ("NKT", "44"), ("WT_MAX", "2000"), ("NWT", "70"), ("QMAX", "60"), ("NQH", "20"), ("NQL", "12"),
               ("OMG_MAX", "600"), ("NOMG", "32"), ("WMAX", "2e5"), ("NW", "280"), ("NWD", "186"), ("DPI_W", "500"), ("DPI_WMIN", "1e-9"),
               ("WIN_MIN", "0"), ("POLI_PASSO_O", "1"), ("POLI_NQR_ALTE", "24"), ("NUQMAX", "1e7"), ("NU", "115"), ("OMP_NUM_THREADS", "1")):
    os.environ.setdefault(k_, v_)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time
import numpy as np
from scipy.interpolate import PchipInterpolator
import mini_sct as m, sct_radiale as sr, sct_poli as sp

R = os.environ.get("TAN_R", "out/report_20261103/mini_sct")
OUT = os.environ.get("TAN_OUT", "out/report_20261110")
QC = float(os.environ.get("TAN_QC", "12.0"))           # C converge oltre Q ~ 8 a .75 (coppie buca-buca fino a kF_up + ~6)
KT = [6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
KC = [4.0, 5.0, 6.0]
KG = np.geomspace(4.0, 48.0, 20)
os.makedirs(OUT, exist_ok=True)                      # nodi per l'integrale della coda oltre k_c


def gamma_inv(tag, P, tu, td, su, sd):
    """Gamma^-1 sulla maglia come in sct_poli.passo (tabella della bolla in cache)"""
    mu, md = 1 + P, 1 - P
    ku, kd = np.sqrt(mu), np.sqrt(md)
    q = np.unique(m.righe_q(mu, md))
    f = f"{OUT}/tab_{tag}.npz"
    if os.path.exists(f) and np.load(f)["tab"].shape == (q.size, m.OMG.size):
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


def n_tan(qm, su, sd, ks):
    """n_s(k) dalle coppie (Q < QC) per le due specie: (len(ks), 2) [up, dn]"""
    E = {"up": lambda p: p * p - su.kf ** 2 + su.d0(np.clip(p, su.kt[0], su.kt[-1])),
         "dn": lambda p: p * p - sd.kf ** 2 + sd.d0(np.clip(p, sd.kt[0], sd.kt[-1]))}
    sel = qm <= QC
    ql = qm[sel]
    Qm, dQ = 0.5 * (ql[:-1] + ql[1:]), np.diff(ql)
    fq = Qm / (2 * np.pi)
    xg, wg = np.polynomial.legendre.leggauss(96)
    th, wth = 0.5 * np.pi * (xg + 1), 0.5 * wg
    e = np.geomspace(1e-12, 1e8, int(os.environ.get("TAN_NE", "400")))

    def celle(g):
        g0, g1 = g[:, :-1], g[:, 1:]
        r = g1 / g0
        with np.errstate(all="ignore"):
            v = np.log(r) / (g1 - g0)
        return np.where(np.abs(r - 1.0) < 1e-6, 2.0 / (g0 + g1), v) * dQ[None, :]

    pan = [(s, e, celle(sp._gi_vec(s * e)[:, sel]) * fq[None, :]) for s in (-1.0, 1.0)]
    out = np.zeros((len(ks), 2))
    for i, k in enumerate(ks):
        p = np.sqrt(np.maximum(Qm[:, None] ** 2 + k * k - 2 * Qm[:, None] * k * np.cos(th)[None, :], 0.0))
        for j, (s_, sb) in enumerate((("up", "dn"), ("dn", "up"))):
            a, b = float(E[s_](k)), E[sb](p)
            tot = 0.0
            for s, ee, C in pan:
                K = (1.0 / (1j * (s * ee)[:, None, None] - a - b[None, :, :]) ** 2) @ wth
                tot += sp.simpson(np.sum(C * K, axis=1) * ee, x=np.log(ee))
            out[i, j] = float((-tot / (2 * np.pi)).real)
    return out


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
    nt = n_tan(qm, su, sd, KT)
    Rt = np.array([nt[i] * (k * k + a0(k) / 2) ** 2 for i, k in enumerate(KT)])       # (len(KT), 2)
    C = float(np.median(Rt[1:4]))                                                        # k 8-12, due specie
    ngs = n_tan(qm, su, sd, KG)                                                          # coda dalle coppie, per specie (a k ~ 6 differiscono)
    dens = {"up": sp.densita(su, kmax=tu["k"][-1]), "dn": sp.densita(sd, kmax=td["k"][-1])}
    Rd = {s: np.interp(KT, dens[s][1], dens[s][2]) * np.array([(k * k + a0(k) / 2) ** 2 for k in KT]) for s in ("up", "dn")}
    righe.append(f"{tag:12s} C dalle coppie {C:.4f}   (Q < {QC})")
    righe.append("    k:              " + " ".join(f"{k:7.1f}" for k in KT))
    righe.append("    R coppie up/dn: " + " ".join(f"{a:7.3f}" for a in Rt[:, 0]) + "  /" + " ".join(f"{b:7.3f}" for b in Rt[:, 1]))
    righe.append("    R da G   up:    " + " ".join(f"{a:7.3f}" for a in Rd["up"]))
    righe.append("    R da G   dn:    " + " ".join(f"{a:7.3f}" for a in Rd["dn"]))
    for s, kf in (("up", ku), ("dn", kd)):
        _, k, nk = dens[s]
        ng = ngs[:, 0 if s == "up" else 1]
        nl = kf ** 2 / (4 * np.pi)
        v, salto = [], []
        lg = np.log(KG)
        for kc in KC:
            mm = k < kc
            dentro = np.trapezoid(np.append(k[mm] * nk[mm], kc * np.interp(kc, k, nk)), np.append(k[mm], kc)) / (2 * np.pi)
            kk = np.unique(np.concatenate(([kc], KG[KG > kc])))
            nn = np.exp(np.interp(np.log(kk), lg, np.log(np.maximum(ng, 1e-300))))       # n dalle coppie, interpolata in log-log
            coda = np.trapezoid(kk * nn, kk) / (2 * np.pi) + nn[-1] * (kk[-1] ** 2 + a0(kk[-1]) / 2) ** 2 / (4 * np.pi * (kk[-1] ** 2 + a0(kk[-1]) / 2))
            v.append((dentro + coda) / nl)
            salto.append(np.interp(kc, k, nk) / nn[0] - 1)
        righe.append(f"    n/lib {s} (G fino a k_c, coppie oltre) k_c " + " ".join(f"{kc:g}" for kc in KC) + ": " + " ".join(f"{x:.4f}" for x in v)
                     + "   | n_G/n_coppie - 1 a k_c: " + " ".join(f"{x:+.3f}" for x in salto))
    print("\n".join(righe[-7:]), flush=True)
os.makedirs(OUT, exist_ok=True)
f = f"{OUT}/tan_c_{sys.argv[1]}_{sys.argv[-1]}.txt"
open(f, "w").write("\n".join(righe) + "\n")
print(f"tabella {f}")
