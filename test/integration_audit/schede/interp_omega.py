#!/usr/bin/env python3
"""W < 0 ad alta P: viene dall'interpolazione di Gamma^-1 fra le righe in Omega (lineare in log O, ~3 righe per decade) o dai nodi in O di Sigma?
Sigma(k, iw) dalla tabella di Pi gia' salvata (segno_wup.py, USCITA_tab.npz), stesse righe, tre varianti:
  lin    come il ciclo
  pchip  G_OINT=pchip: cubica monotona in log O fra le stesse righe
  nse2   come lin con il doppio dei nodi in O di Sigma (NSE, NSM)
Stampa per ogni k: nodi con W < 0, W a qualche w, n(k).
Uso (radice di SLIM, env del ciclo, WIN_MIN=0 compreso): interp_omega.py P STATO.npz TABELLA_tab.npz"""
import os, sys, time
import numpy as np
A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s
import mini_sct as m
from scipy.interpolate import PchipInterpolator

P, f, ft = float(A[1]), A[2], A[3]
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
WT, NKT = s.WT, s.NKT
z = np.load(f)
tu = s.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
td = s.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
s._G.update(mu=mu, md=md, tu=tu, td=td)
c = np.load(ft)
q, tab = c["q"], c["loc"] + c["dp"]
qm = m.maglia_q(mu, md, q)
p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
ref = float(p0[np.flatnonzero(win)[int(np.argmax(p0[win]))]])
sh = float(tu["d"][-1, NKT].real + td["d"][-1, NKT].real)
g = np.empty((qm.size, m.OMG.size), dtype=complex)
for j in range(m.OMG.size):
    O = float(m.OMG[j])
    rq = np.log(np.maximum(q * q / 2 - (mu + md) + sh, 1.0) - 1j * O) / (8 * np.pi) if O >= 1.0 else 0.0
    rm = np.log(np.maximum(qm * qm / 2 - (mu + md) + sh, 1.0) - 1j * O) / (8 * np.pi) if O >= 1.0 else 0.0
    y = tab[:, j] + rq
    g[:, j] = PchipInterpolator(q, y.real)(qm) + 1j * PchipInterpolator(q, y.imag)(qm) - rm
g[:, 0] = g[:, 0].real + 1e-14j
s._G.update(qm=qm, ginv=g - ref - m.DELTA, lx=np.log(np.concatenate(([0.01 * m.OMG[1]], m.OMG[1:]))))
nse, nsm = int(os.environ.get("NSE", "70")), int(os.environ.get("NSM", "20"))
VAR = {"lin": dict(G_OINT="lin", NSE=str(nse), NSM=str(nsm)), "pchip": dict(G_OINT="pchip", NSE=str(nse), NSM=str(nsm)),
       "nse2": dict(G_OINT="lin", NSE=str(2 * nse), NSM=str(2 * nsm))}
for k in list(VAR):
    VAR[k]["SIG_DIFF"] = "0"
    VAR[k + "D"] = dict(VAR[k], SIG_DIFF="1")                           # D: Sigma(iw) - Sigma(0) come un solo integrale (SIG_DIFF=1)
VAR["nseH" + "D"] = dict(G_OINT="lin", NSE=str(nse // 2), NSM=str(nsm // 2), SIG_DIFF="1")     # tutte le chiavi in ogni variante: i processi del pool si riusano
VAR = {k: VAR[k] for k in os.environ.get("VARIANTI", "lin linD nse2D nseHD pchipD").split()}
KS = {"up": (0.0, 0.3, 3.0), "dn": (0.0, 0.3, 6.5)}
lavori = []
for sp, kf, mu_p, tp, mu_s in (("up", ku, md, td, mu), ("dn", kd, mu, tu, md)):
    dnu = s.tab_w(tp, s.NUQ)
    for v in VAR:
        for dk in KS[sp]:
            lavori.append((sp, v, dk, kf + dk, mu_p, tp["k"], dnu, mu_s))


def lavora(a):
    sp, v, dk, k, mu_p, kt, dnu, mu_s = a
    os.environ.update(VAR[v])
    return s._sk((float(k), mu_p, kt, dnu))


t0 = time.time()
with s.pool() as ex:
    out = list(ex.map(lavora, lavori, chunksize=1))
print(f"P {P}: {len(lavori)} chiamate in {time.time() - t0:.0f} s, sh {sh:.1f}")
res = {(a[0], a[1], a[2]): (a, v) for a, v in zip(lavori, out)}
lw = np.log(WT)
sel = [int(np.argmin(np.abs(WT - x))) for x in (0.27, 0.86, 2.8, 8.9, 28, 89)]
print("W(k, w) = -Im[Sigma(k, iw) - Sigma(kF, 0)] a w = " + " ".join(f"{WT[j]:.2g}" for j in sel))
for sp in KS:
    for v in VAR:
        s0 = res[(sp, v, 0.0)][1][0]
        for dk in KS[sp]:
            a, val = res[(sp, v, dk)]
            k, mu_s = a[3], a[7]
            D = val[1:] - s0
            W, R = -D.imag, D.real
            lf = np.linspace(lw[0], lw[-1], 3000)
            wf = np.exp(lf)
            E = k * k - mu_s + PchipInterpolator(lw, R)(lf)
            G = wf + PchipInterpolator(lw, W)(lf)
            I = np.trapezoid(-E / (G * G + E * E) * wf, lf)
            lo = -np.sign(E[0]) * np.arctan(G[0] / max(abs(E[0]), 1e-300))
            hi = -np.sign(E[-1]) * (0.5 * np.pi - np.arctan(G[-1] / max(abs(E[-1]), 1e-300)))
            n = 0.5 + (I + lo + hi) / np.pi
            print(f"  {sp} {v:7s} k-kF {dk:4.2f}: W<0 {int(np.sum(W < 0)):2d}/{W.size}  W " + " ".join(f"{W[j]:+.4f}" for j in sel) + f"  n {n:+.3e}", flush=True)
