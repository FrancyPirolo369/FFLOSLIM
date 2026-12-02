#!/usr/bin/env python3
"""W < 0 ad alta P: Gamma^-1 fra le righe della tabella (interpolata in Q e in O) contro righe esatte in piu'.
  QADD="1.44 1.64 ..."  righe in Q/Q_FF in piu', a tutte le O della tabella (Pi locale + dPi esatti)
  OADD="0.3 0.6 ..."    colonne in O in piu': esatte sulle righe con Q/Q_FF in [OQ_LO, OQ_HI], interpolate come nel ciclo sulle altre
Poi Sigma_up(kF) e Sigma_dn(kF + 6.5) a poche w (WSEL), con NSE:NSM grandi, sulla tabella vecchia e su quella nuova.
Uso (radice di SLIM, env del ciclo con WIN_MIN=0): tab_fitta.py P STATO.npz TABELLA_tab.npz NUOVA_tab.npz"""
import os, sys, time
import numpy as np
A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s
import mini_sct as m
from scipy.interpolate import PchipInterpolator

P, f, ft, fn = float(A[1]), A[2], A[3], A[4]
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
NKT, WT = s.NKT, s.WT
z = np.load(f)
tu = s.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
td = s.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
s._G.update(mu=mu, md=md, tu=tu, td=td)
lu = (WT, np.maximum(-tu["d"][:, NKT].imag, 1e-300), tu["d"][:, NKT].real)
ld = (WT, np.maximum(-td["d"][:, NKT].imag, 1e-300), td["d"][:, NKT].real)
sh = float(tu["d"][-1, NKT].real + td["d"][-1, NKT].real)
c = np.load(ft)
q0, t0_ = c["q"], c["loc"] + c["dp"]
O0 = m.OMG.copy()


def esatto(QO):
    with s.pool() as ex:
        lo = list(ex.map(s._pi, [(Q, O, lu, ld, mu, md) for Q, O in QO], chunksize=1))
        dp = list(ex.map(s._dpi, [(float(Q), float(O)) for Q, O in QO], chunksize=1))
    return np.array(lo, dtype=complex) + np.array(dp, dtype=complex)


t0 = time.time()
q, tab, OM = q0, t0_, O0
if os.path.exists(fn):
    c = np.load(fn)
    q, tab, OM = c["q"], c["tab"], c["om"]
else:
    qa = np.array([float(x) for x in os.environ.get("QADD", "").split()]) * qff
    if qa.size:
        nuove = esatto([(Q, O) for Q in qa for O in OM]).reshape(qa.size, OM.size)
        q = np.concatenate((q, qa))
        tab = np.concatenate((tab, nuove))
        o = np.argsort(q)
        q, tab = q[o], tab[o]
    oa = np.array([float(x) for x in os.environ.get("OADD", "").split()])
    if oa.size:
        # come gi(): sotto G_OC lineare in log O su Gamma^-1, sopra sulla parte senza il log del vuoto
        lx = np.log(np.concatenate(([0.01 * OM[1]], OM[1:])))
        a0 = np.maximum(q * q / 2 - (mu + md) + sh, 1.0)
        h = tab + np.where(OM[None, :] >= 1.0, np.log(a0[:, None] - 1j * OM[None, :]) / (8 * np.pi), 0.0)
        add = np.empty((q.size, oa.size), dtype=complex)
        for i, O in enumerate(oa):
            j = int(np.clip(np.searchsorted(lx, np.log(O)) - 1, 0, lx.size - 2))
            t = (np.log(O) - lx[j]) / (lx[j + 1] - lx[j])
            v = (1 - t) * h[:, j] + t * h[:, j + 1]
            add[:, i] = v - (np.log(a0 - 1j * O) / (8 * np.pi) if O >= 1.0 else 0.0)
        sel = np.flatnonzero((q / qff >= float(os.environ.get("OQ_LO", "0.9"))) & (q / qff <= float(os.environ.get("OQ_HI", "4.0"))))
        ex_ = esatto([(q[i], O) for i in sel for O in oa]).reshape(sel.size, oa.size)
        print(f"colonne in piu': esatto - interpolato, max |.| sulle righe calcolate = {np.max(np.abs(ex_ - add[sel])):.2e}"
              f" (Re {np.max(np.abs((ex_ - add[sel]).real)):.2e}); per riga (Q/Q_FF: max Re): "
              + " ".join(f"{q[i] / qff:.2f}:{np.max(np.abs((ex_ - add[sel])[r].real)):.1e}" for r, i in enumerate(sel[:: max(1, sel.size // 12)])))
        add[sel] = ex_
        OM = np.concatenate((OM, oa))
        tab = np.concatenate((tab, add), axis=1)
        o = np.argsort(OM)
        OM, tab = OM[o], tab[:, o]
    np.savez(fn, q=q, tab=tab, om=OM)
print(f"tabella nuova: {q.size} righe x {OM.size} colonne, {time.time() - t0:.0f} s", flush=True)


def prepara(q, tab, OM):
    m.OMG = OM
    qm = m.maglia_q(mu, md, q)
    p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
    win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
    ref = float(p0[np.flatnonzero(win)[int(np.argmax(p0[win]))]])
    g = np.empty((qm.size, OM.size), dtype=complex)
    for j in range(OM.size):
        O = float(OM[j])
        rq = np.log(np.maximum(q * q / 2 - (mu + md) + sh, 1.0) - 1j * O) / (8 * np.pi) if O >= 1.0 else 0.0
        rm = np.log(np.maximum(qm * qm / 2 - (mu + md) + sh, 1.0) - 1j * O) / (8 * np.pi) if O >= 1.0 else 0.0
        y = tab[:, j] + rq
        g[:, j] = PchipInterpolator(q, y.real)(qm) + 1j * PchipInterpolator(q, y.imag)(qm) - rm
    g[:, 0] = g[:, 0].real + 1e-14j
    s._G.update(qm=qm, ginv=g - ref - m.DELTA, lx=np.log(np.concatenate(([0.01 * OM[1]], OM[1:]))))
    s._G.pop("h", None)


WSEL = np.array([float(x) for x in os.environ.get("WSEL", "0.27 0.86 2.8 8.9 29 92").split()])
s._G["wt_sigma"] = WSEL
os.environ.update(NSE=os.environ.get("NSE_T", "520"), NSM=os.environ.get("NSM_T", "280"))
KS = [("up", ku, md, td, 0.0), ("up", ku, md, td, 0.3), ("dn", kd, mu, tu, 6.5)]


def sigme():
    lav = [(float(kf + dk), mu_p, tp["k"], s.tab_w(tp, s.NUQ)) for _, kf, mu_p, tp, dk in KS]
    with s.pool() as ex:
        return list(ex.map(s._sk, lav, chunksize=1))


for nome, (qq, tt, oo) in (("vecchia", (q0, t0_, O0)), ("nuova", (q, tab, OM))):
    prepara(qq, tt, oo)
    t1 = time.time()
    r = sigme()
    print(f"{nome} ({qq.size} x {oo.size}, Sigma {time.time() - t1:.0f} s): W = -Im[Sigma(k, iw) - Sigma(k, 0)] a w = " + " ".join(f"{x:.3g}" for x in WSEL))
    for (sp, *_, dk), v in zip(KS, r):
        W = -(v[1:] - v[0]).imag
        print(f"  {sp} k-kF {dk:3.1f}  W " + " ".join(f"{x:+.5f}" for x in W), flush=True)
