#!/usr/bin/env python3
"""Il contact Delta_inf^2 = -int Q dQ/(2 pi) int_{W<0} A_pair senza depositi a cappello (26 ott).
Produzione: A_pair della coppia spostata (density/proxy_pair_pinned.npz, poli molli depositati sui due nodi che li
racchiudono, fra i quali anche il nodo W = 0) integrata col trapezio su W <= 0 (density.pair_contact_from_shifted_table).
Qui: Gamma_s^-1 = Gamma^-1 - ReG^-1(Q*,0) - delta dalla tabella (pairbuild/pair/pair_gamma_table.npz), Re e Im lineari
fra i nodi in W (come li vede il motore); A = ImG^-1 / (pi |G^-1|^2) integrata su W < 0 con nodi infittiti attorno
a ogni zero di ReG^-1 (larghezza gamma = |ImG^-1| / |dReG^-1/dW|) e verso W = 0-.  Poli = zeri di ReG^-1 a W < 0 con
gamma < 1e-3: peso esatto sign(W) / |dReG^-1/dW| (Lorentziana stretta); continuo = il resto.
Stampa per fasce di Q: produzione, esatto, di cui poli occupati, e gli zeri di ReG^-1 vicino a W = 0 (|W| < 0.05).
Uso (dalla radice di SLIM): python3 test/integration_audit/sigma_eps_ir/contact_poles.py [ITERDIR ...]"""
import os
import sys

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.density import pair_contact_from_shifted_table

DELTA = 1.0e-6
STATES = sys.argv[1:] or ["out/cluster/P0p97_m93z/iter001", "out/cluster/P0p97_m93z/iter002", "out/cluster/P0p98_m68y/iter003"]
BANDS = ((0.0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 2.0), (2.0, 1e9))


def row_exact(w, re, im):
    """int_{W<0} A dW con Re, Im lineari fra i nodi; poli occupati separati.  Ritorna (totale, poli, zeri vicini a 0)"""
    neg = w < 0
    wn, rn, inn = w[neg], re[neg], im[neg]
    wn = np.append(wn, 0.0)
    rn = np.append(rn, np.interp(0.0, w, re))
    inn = np.append(inn, np.interp(0.0, w, im))
    extra = [-np.geomspace(1e-10, abs(wn[0]), 400)]
    poles, near = 0.0, []
    for i in np.flatnonzero(np.sign(rn[:-1]) * np.sign(rn[1:]) < 0):
        h = wn[i + 1] - wn[i]
        x = wn[i] - rn[i] * h / (rn[i + 1] - rn[i])
        slope = (rn[i + 1] - rn[i]) / h
        g = abs(np.interp(x, wn, inn)) / abs(slope)
        if abs(x) < 0.05:
            near.append((x, g, 1.0 / abs(slope)))
        span = max(200.0 * g, 4.0 * h)
        u = np.linspace(-np.arctan(span / max(g, 1e-300)), np.arctan(span / max(g, 1e-300)), 4001)
        extra.append(x + max(g, 1e-300) * np.tan(u))
        if g < 1e-3:
            poles += -1.0 / abs(slope)        # peso intero della Lorentziana stretta a W < 0
    xx = np.unique(np.clip(np.concatenate([wn] + extra), wn[0], 0.0))
    r = np.interp(xx, wn, rn)
    ii = np.interp(xx, wn, inn)
    a = ii / (np.pi * (r * r + ii * ii) + 1e-300)
    return float(np.trapezoid(a, xx)), poles, near


for d in STATES:
    t = np.load(os.path.join(d, "pairbuild/pair/pair_gamma_table.npz"), allow_pickle=True)
    pp = np.load(os.path.join(d, "density/proxy_pair_pinned.npz"))
    q, w = np.asarray(t["q"]).ravel(), np.asarray(t["omega"]).ravel()
    i0 = int(np.argmin(np.abs(w)))
    qff = np.sqrt(float(t["mu_up"])) - np.sqrt(float(t["mu_dn"]))
    qs = float(pp["pair_q_selected"])
    re = np.asarray(t["ReInvGamma"]) - (np.interp(qs, q, np.asarray(t["ReInvGamma"])[:, i0]) + DELTA)
    im = np.asarray(t["ImInvGamma"])
    prod_d2, _ = pair_contact_from_shifted_table(pp["q"], pp["omega"], pp["A_pair"])
    rows = [row_exact(w, re[j], im[j]) for j in range(q.size)]
    tot = np.array([r[0] for r in rows])
    pol = np.array([r[1] for r in rows])
    ex_d2 = -float(np.trapezoid(q * tot, q) / (2 * np.pi))
    pol_d2 = -float(np.trapezoid(q * pol, q) / (2 * np.pi))
    qa, wa, A = np.asarray(pp["q"]), np.asarray(pp["omega"]), np.asarray(pp["A_pair"])
    occ_prod = np.array([np.trapezoid(a[wa <= 0], wa[wa <= 0]) for a in A])
    print(f"\n{d}: pin {qs / qff:.3f} qff;  Delta^2 produzione {prod_d2:.3f}  esatto {ex_d2:.3f}  di cui poli occupati {pol_d2:.3f}")
    print("   fascia Q/qff   produzione   esatto   poli occupati")
    for lo, hi in BANDS:
        mq = (q >= lo * qff) & (q < hi * qff)
        ma = (qa >= lo * qff) & (qa < hi * qff)
        f = lambda qq, y, m: -float(np.trapezoid(qq[m] * y[m], qq[m]) / (2 * np.pi)) if m.sum() > 1 else 0.0
        print(f"   [{lo:4.1f},{hi:5.1f})    {f(qa, occ_prod, ma):9.3f}  {f(q, tot, mq):9.3f}  {f(q, pol, mq):9.3f}")
    nz = [(q[j], x, g, z) for j, r in enumerate(rows) for (x, g, z) in r[2] if q[j] <= 3 * qff]
    print(f"   zeri di ReG^-1 a -0.05 < W < 0 con Q <= 3 qff: {len(nz)}" + "".join(
        f"\n      Q {qq / qff:.3f} qff: W {x:+.2e}, larghezza {g:.1e}, peso {z:.2e}" for qq, x, g, z in nz[:10]))
