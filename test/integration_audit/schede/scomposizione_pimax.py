#!/usr/bin/env python3
"""Da dove viene la dipendenza di Pi_max da d a P fissa (26 nov, Z non va come sqrt(P - Pc)).
Stati Matsubara alla stessa P e d diverse: Re Pi(Q*, 0) = int dw f(w) scomposto per decadi di |w| (frequenza fermionica), con le
stesse formule di sct_poli.colonna (parte chiusa: G locale su tutti i nodi + [due poli - locale] sui nodi fini; resto liscio S).
Se la differenza fra gli stati sta a |w| <~ w* (scala di coerenza, ~ (C Z)^2) e' la retroazione dei fermioni critici; se sta ad alta
|w| o nel resto e' altro.  Va lanciato con l'ambiente di test/ricetta_poliIR.env (WT_MIN 1e-10: copre anche gli stati IR).
Uso (da X_FFLO_SLIM):  set -a; source test/ricetta_poliIR.env; set +a
  FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/scomposizione_pimax.py 0.45 M0.45poliIR1em6 M0.45poliD1em5 M0.45poliD1em4"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

import mini_sct as m
import sct_poli as sp
import sct_radiale as sr

R = "out/report_20261103/mini_sct/"
P = float(sys.argv[1])
NOMI = sys.argv[2:]
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
ED = 10.0 ** np.arange(-12, 7)                     # bordi delle decadi in |w|


def f_chiusa(Q, su, sd, w, locale):
    nu = -w
    if locale:
        ra, za, rb, zb = np.array([1.0]), su.zl(w)[None, :], np.array([1.0]), sd.zl(nu)[None, :]
    else:
        (ra, za), (rb, zb) = su.poli(w), sd.poli(nu)
    f = 0j
    for i in range(ra.size):
        for j in range(rb.size):
            f = f + ra[i] * rb[j] * sp.hbes(-za[i], -zb[j], Q)
    return f.real / (4 * np.pi ** 2)


def in_decadi(w, f, acc):
    """trapezio pannello per pannello, contributo assegnato alla decade del punto medio geometrico in |w|"""
    c = 0.5 * (f[1:] + f[:-1]) * np.diff(w)
    a = np.sqrt(np.abs(w[1:] * w[:-1]))
    acc += np.histogram(a, bins=ED, weights=c)[0]


def resto_per_w(Q, su, sd, acc):
    """come sct_poli.colonna(solo='resto') per una riga, con i contributi per decade di |w|"""
    nth, nk = int(os.environ.get("POLI_NTH", "48")), int(os.environ.get("POLI_NKSS", "160"))
    xg, wg = np.polynomial.legendre.leggauss(nth)
    th = 0.5 * np.pi * (xg + 1)
    wth = 0.5 * np.pi * wg
    edges = np.unique(np.concatenate(([0.0], su.kf + np.array([-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3]),
                                      sd.kf + np.array([-0.3, -0.1, -0.03, 0.0, 0.03, 0.1, 0.3]), [1.5, 3.0, 6.0, 12.0, 25.0, 60.0])))
    edges = edges[edges >= 0]
    xk, wk = np.polynomial.legendre.leggauss(max(4, nk // (edges.size - 1)))
    kg = np.concatenate([0.5 * (b - a) * (xk + 1) + a for a, b in zip(edges[:-1], edges[1:])])
    wkg = np.concatenate([0.5 * (b - a) * wk for a, b in zip(edges[:-1], edges[1:])]) * kg
    pu, pd = sp.griglia_p(su), sp.griglia_p(sd)
    for w in sr._nodi_w(0.0):
        nu = -w
        Tu, Td = su.S(w, pu), sd.S(nu, pd)
        Su_g = sp.interp_p(pu, Tu, kg)
        k1, w1 = sp.nodi_ts([su.kf, abs(Q - sd.kf), Q + sd.kf])
        k2, w2 = sp.nodi_ts([sd.kf, abs(Q - su.kf), Q + su.kf])
        f1 = (sp.interp_p(pu, Tu, k1) * sd.angp(Q, k1, nu)) @ (w1 * k1)
        f2 = (sp.interp_p(pd, Td, k2) * su.angp(Q, k2, w)) @ (w2 * k2)
        p = np.sqrt(np.maximum(kg[None, :] ** 2 - 2 * kg[None, :] * Q * np.cos(th)[:, None] + Q * Q, 0.0))
        Sd_p = sp.interp_p(pd, Td, p)
        fss = np.einsum("wtk,wk,t,k->w", Sd_p, Su_g, wth, wkg)
        in_decadi(w, ((f1 + f2) / (4 * np.pi ** 2) + fss / (4 * np.pi ** 3)).real, acc)


ris = {}
for nome in NOMI:
    z = np.load(R + nome + ".npz")
    tu, td = sp.carica_stato(z, ku, kd)
    su, sd = sp.Stato(tu, ku), sp.Stato(td, kd)
    l = [x for x in open(R + nome + ".log") if "distanza" in x][-1]
    d = float(l.split("distanza ")[1].split()[0])
    g = float(l.split("g stato ")[1].split()[0])
    Q = float(z["xtop"]) * qff
    out = {}
    for tag, QQ in (("Q*", Q), ("Q_FF", qff)):
        loc, due, res = np.zeros(ED.size - 1), np.zeros(ED.size - 1), np.zeros(ED.size - 1)
        for (w,) in m.nodi_w(0.0):
            in_decadi(w, f_chiusa(QQ, su, sd, w, True), loc)
        for w in sr._nodi_w(0.0):
            in_decadi(w, f_chiusa(QQ, su, sd, w, False) - f_chiusa(QQ, su, sd, w, True), due)
        resto_per_w(QQ, su, sd, res)
        out[tag] = (loc, due, res)
    ris[nome] = dict(d=d, g=g, Q=Q, Zu=su.Z, Zd=sd.Z, out=out)
    print(f"{nome}: d {d:.2e} g {g:+.5f} Q* {Q / qff:.4f} Q_FF  Z(lambda0) up {su.Z:.4f} dn {sd.Z:.4f}  "
          f"Pi(Q*) = {sum(x.sum() for x in out['Q*']):.6f} (chiusa {out['Q*'][0].sum() + out['Q*'][1].sum():.6f}, resto {out['Q*'][2].sum():.6f})",
          flush=True)

ref = NOMI[0]
for nome in NOMI[1:]:
    a, b = ris[ref], ris[nome]
    print(f"\n== {nome} - {ref}:  d {a['d']:.1e} -> {b['d']:.1e}   Delta g {b['g'] - a['g']:+.5f}  ->  -Delta g/4pi - Delta d = "
          f"{-(b['g'] - a['g']) / (4 * np.pi) - (b['d'] - a['d']):+.6f}  (atteso = Delta Pi_max)")
    for tag in ("Q*", "Q_FF"):
        dl = [b["out"][tag][i] - a["out"][tag][i] for i in range(3)]
        tot = sum(x.sum() for x in dl)
        print(f"  {tag}: Delta Pi = {tot:+.6f}  (chiusa locale {dl[0].sum():+.6f}, due poli - locale {dl[1].sum():+.6f}, resto {dl[2].sum():+.6f})")
        cum = 0.0
        for i in range(ED.size - 1):
            v = dl[0][i] + dl[1][i] + dl[2][i]
            cum += v
            if abs(v) > 1e-4 * abs(tot) or i == ED.size - 2:
                print(f"    |w| in [{ED[i]:.0e}, {ED[i + 1]:.0e}):  {v:+.6f}   cumulata {cum:+.6f}  ({cum / tot:6.1%})")
