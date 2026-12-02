#!/usr/bin/env python3
"""Coda di n_s(k) a k grande per le due specie dalla strada Sigma -> G -> n(k) (11 nov 2026), per confrontarla con le coppie (tan_c.py).
Gamma ricostruita come in sct_poli.passo, Sigma_up e Sigma_dn ai k di KS con sp._sig_w; n(k) con Sigma(kF, 0) della stessa corsa.
Stampa n(k), n k^4 e (w > WT_MAX) per specie.  Varianti dall'ambiente: FINE_Q=1 (maglia Q fitta agli anelli |Q - k| = kF_partner),
NQH (righe della bolla a Q grande), OMG_MAX/NOMG, WT_MAX/NWT, G_CODA, GI_CUBICA.  TAB = cache della tabella della bolla.
Uso: P=0.75 STATO=... TAB=... OUT=... [KS="6 10 16"] python3 coda_sigma.py"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from scipy.interpolate import PchipInterpolator, CubicSpline
import mini_sct as m, sct_radiale as sr, sct_poli as sp

P = float(os.environ["P"])
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
KS = [float(x) for x in os.environ.get("KS", "2 4 6 8 10 12 16 20 24").split()]
z = np.load(os.environ["STATO"])
tu = sr.riporta(z["wt"], z["ku"], z["du"], z["d0u"], ku)
td = sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd)
su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
sp._P.update(su=su, sd=sd)
q = np.unique(m.righe_q(mu, md))
TAB = os.environ.get("TAB", "")
t0 = time.time()
if TAB and os.path.exists(TAB):
    tab = np.load(TAB)["tab"]
    assert tab.shape == (q.size, m.OMG.size), (tab.shape, q.size, m.OMG.size)
else:
    tab = sp.tabella_pi(q, m.OMG, su, sd)
    if TAB:
        np.savez(TAB, tab=tab, q=q, omg=m.OMG)
print(f"bolla {q.size}x{m.OMG.size} (OMG_MAX {m.OMG[-1]:.0f}) in {time.time() - t0:.0f} s", flush=True)

# Gamma^-1 sulla maglia: come passo()
qm = m.maglia_q(mu, md, q)
if os.environ.get("FINE_Q", "0") == "1":         # maglia fitta attorno agli anelli |Q - k| = kF_partner per ogni k (geometrica verso l'anello)
    g_ = np.geomspace(1e-6, 1.0, 240)
    extra = [np.concatenate((k + s * kf + g_, k + s * kf - g_)) for k in KS for kf in (ku, kd) for s in (-1, 1) if k - kf > 0.5]
    qm = np.unique(np.concatenate([qm] + extra))
    qm = qm[(qm >= q[0]) & (qm <= q[-1])]
    print(f"FINE_Q: maglia {qm.size} punti", flush=True)
p0 = PchipInterpolator(q, tab[:, 0].real)(qm)
qff = ku - kd
win = (qm > float(os.environ.get("WIN_MIN", "0.5")) * qff) & (qm < 2 * qff)
imax = np.flatnonzero(win)[int(np.argmax(p0[win]))]
ref = float(p0[imax])
NKT = sr.NKT
sh = float(tu["d"][-1, NKT].real + td["d"][-1, NKT].real)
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
sp._P["S_dn"], sp._P["S_up"] = sp._tab_S(sd), sp._tab_S(su)
sp._P["dn"], sp._P["up"] = sd, su
KSd, KSu = np.array([kd] + KS), np.array([ku] + KS)
sp._P["ks_up"], sp._P["AS_up"] = KSd, sp._prep_AS("up", KSd)       # Sigma_dn: partner up
sp._P["ks_dn"], sp._P["AS_dn"] = KSu, sp._prep_AS("dn", KSu)       # Sigma_up: partner dn
print(f"Q_pin {qm[imax]:.5f}, sh {sh:.3f}, WT {sp.WT[0]:.0e}..{sp.WT[-1]:.0f} ({sp.WT.size}), maglia {qm.size}", flush=True)
t0 = time.time()
with ProcessPoolExecutor(int(os.environ.get("WORKERS", "11")), mp_context=mp.get_context("fork")) as ex:
    ssd = np.array(list(ex.map(sp._sig_w, [("up", j) for j in range(-1, sp.WT.size)], chunksize=1))).T    # (Nk, 1 + NWT)
    ssu = np.array(list(ex.map(sp._sig_w, [("dn", j) for j in range(-1, sp.WT.size)], chunksize=1))).T
print(f"Sigma a {KSd.size} k per specie in {time.time() - t0:.0f} s", flush=True)
np.savez(os.environ["OUT"], ks=np.array(KS), ssd=ssd, ssu=ssu, wt=sp.WT, kd=kd, ku=ku)


def nk_uno(k, kf, s0, sw, s00, wt):
    """n(k) da D = Sigma - Sigma(kF, 0) sui nodi wt (spline in ln w, congelata oltre), stimatore di sct_poli.densita;
    ritorna (totale, parte w > wt[-1])"""
    d0, d = s0 - s00, sw - s00
    cr, ci = CubicSpline(np.log(wt), d.real), CubicSpline(np.log(wt), d.imag)
    w = np.geomspace(1e-14, 1e10, 6000)
    lx = np.log(np.clip(w, wt[0], wt[-1]))
    D = cr(lx) + 1j * ci(lx)
    lo = w < wt[0]
    D[lo] = d0 + (D[lo] - d0) * (w[lo] / wt[0])
    G = 1.0 / (1j * w - (k * k - kf * kf) - D)
    a = 1j * w - k * k - 1.0
    f = (G - (1.0 / a - (kf ** 2 + 1.0) / a ** 2)).real / np.pi
    alto = w >= wt[-1]
    return np.trapezoid(f, w), np.trapezoid(f[alto], w[alto])


wt = sp.WT
a0h = lambda i: 0.5 * float((ssd[i + 1, 0] - ssd[0, 0]).real + (ssu[i + 1, 0] - ssu[0, 0]).real - (kd ** 2 + ku ** 2))
print("     k |  n_dn(k)     n_dn k^4  (w>WT)   |  n_up(k)     n_up k^4  (w>WT)   | ReD_dn(k,0) ReD_up(k,0) |  R_dn    R_up   (R = n (k^2 + a0/2)^2)")
for i, k in enumerate(KS):
    nd, nda = nk_uno(k, kd, ssd[i + 1, 0], ssd[i + 1, 1:], ssd[0, 0], wt)
    nu_, nua = nk_uno(k, ku, ssu[i + 1, 0], ssu[i + 1, 1:], ssu[0, 0], wt)
    print(f"  {k:5.1f} | {nd:+.3e}  {nd * k ** 4:8.3f}  {nda:+.2e} | {nu_:+.3e}  {nu_ * k ** 4:8.3f}  {nua:+.2e} | "
          f"{(ssd[i + 1, 0] - ssd[0, 0]).real:9.3f} {(ssu[i + 1, 0] - ssu[0, 0]).real:9.3f} | "
          f"{nd * (k * k + a0h(i)) ** 2:6.3f} {nu_ * (k * k + a0h(i)) ** 2:6.3f}", flush=True)
print(f"Im Sigma(kF, 0): dn {ssd[0, 0].imag:+.2e}  up {ssu[0, 0].imag:+.2e}")
