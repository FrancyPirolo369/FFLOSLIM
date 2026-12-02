#!/usr/bin/env python3
"""Prove locali per delta -> 0 in Matsubara (23 nov 2026).  Uno stato salvato, la tabella della bolla UNA volta (cache TAB), poi per ogni
variante "delta:G_IR:QM_PIN_N" la Gamma come nel ciclo (sct_poli.parte_gamma, tabella passata) e:
  1. Gamma^-1(Q*, iO) al pin e K(O) = int_{Q_FF/2}^{2 Q_FF} Q dQ/(2 pi) Gamma(Q, iO) (le celle di _sig_w, senza partner) per O da 1e-13 a
     0.1, con l'esponente locale d ln|K|/d ln O: critico (Gamma^-1 ~ c x^2 + gamma O^b) -> -b/2; tagliato (delta, maglia, griglia) -> 0;
  2. UN passo di Sigma_s(kF_s, iw) dallo stato (solo k = kF, _sig_w), Z(w) = 1/(1 + |Im D|/w) e esponente locale di |Im D|, contro lo
     stato d'ingresso.
Griglie (OMG, WT, SIG_EMIN, NSE, ...) dall'ambiente, come il ciclo: per confrontare griglie diverse si lancia due volte.
Uso (da X_FFLO_SLIM, con la ricetta sorgente):  P=0.40 STATO=... TAB=... OUT=... VARIANTI="1e-6:statico:0 0:pot:60" \
    PYTHONPATH=test/integration_audit python3 test/integration_audit/delta0_prova.py"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import mini_sct as m
import sct_radiale as sr
import sct_poli as sp

P = float(os.environ["P"])
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
NKT = sr.NKT
WT = sp.WT
OUT = os.environ["OUT"]
os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)

z = np.load(os.environ["STATO"])
tu, td = sp.carica_stato(z, ku, kd)
su0, sd0 = sp.Stato(tu, ku), sp.Stato(td, kd)
q = np.unique(m.righe_q(mu, md))
TAB = os.environ["TAB"]
t0 = time.time()
if os.path.exists(TAB):
    c = np.load(TAB)
    tab = c["tab"]
    assert tab.shape == (q.size, m.OMG.size) and np.allclose(c["omg"], m.OMG) and np.allclose(c["q"], q), "cache di un'altra griglia"
    print(f"bolla dalla cache {TAB}", flush=True)
else:
    tab = sp.tabella_pi(q, m.OMG, su0, sd0)
    np.savez(TAB, tab=tab, q=q, omg=m.OMG)
    print(f"bolla {q.size}x{m.OMG.size} in {time.time() - t0:.0f} s -> {TAB}", flush=True)

OD = np.geomspace(1e-13, 0.1, 49)
WS = np.array([1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])


def esponente(x, y):
    return np.gradient(np.log(np.abs(y)), np.log(x))


def riga_kf(nome, w, imd):
    """Z e esponente locale di |Im D(kF, iw)| ai w di WS (spline in ln w sui nodi WT)"""
    a = esponente(w, imd)
    Z = 1.0 / (1.0 + np.abs(imd) / w)
    lw = np.log(w)
    sel = WS[(WS >= w[0]) & (WS <= w[-1])]
    zz = " ".join(f"{np.interp(np.log(x), lw, Z):.3e}" for x in sel)
    aa = " ".join(f"{np.interp(np.log(x), lw, a):5.2f}" for x in sel)
    return f"      {nome}: w     " + " ".join(f"{x:9.0e}" for x in sel) + f"\n          Z     {zz}\n          alpha " + aa


print(f"P {P}, stato {os.environ['STATO']}, OMG {m.OMG[1]:.0e}..{m.OMG[-1]:.0f} ({m.OMG.size - 1}), WT {WT[0]:.0e}..{WT[-1]:.0f} "
      f"({WT.size}), SIG_EMIN {os.environ.get('SIG_EMIN', '1e-10')}", flush=True)
print("stato d'ingresso a kF:")
print(riga_kf("up", WT, tu["d"][:, NKT].imag))
print(riga_kf("dn", WT, td["d"][:, NKT].imag), flush=True)

ris = {}
for var in os.environ.get("VARIANTI", "1e-6:statico:0").split():
    dl, gir, npin = var.split(":")
    m.DELTA = float(dl)
    os.environ["G_IR"], os.environ["QM_PIN_N"] = gir, npin
    t0 = time.time()
    info = sp.parte_gamma(tu, td, P, "max", tab=tab)
    qm, imax = sp._P["qm"], sp._P["imax"]
    G = sp._gi_vec(OD)
    Cl = sp._celle(G)
    Qm = 0.5 * (qm[:-1] + qm[1:])
    sel = (Qm > 0.5 * qff) & (Qm < 2 * qff)
    K = (Cl[:, sel] * (Qm[sel] / (2 * np.pi))[None, :]).sum(axis=1)
    aK = esponente(OD, K)
    gq = G[:, imax] - sp._P["ginv"][imax, 0].real
    print(f"\n== variante delta {dl} G_IR {gir} QM_PIN_N {npin}: Q*/Q_FF {qm[imax] / qff:.5f}, maglia {qm.size}, "
          f"g {info['g']:+.5f}, Gamma^-1(Q*,0) {sp._P['ginv'][imax, 0].real:.3e}", flush=True)
    print("   O        Gamma^-1(Q*,iO)-stat (re, im)   |K(O)|     d ln|K|/d ln O")
    for i in range(0, OD.size, 3):
        print(f"   {OD[i]:.1e}  {gq[i].real:+.3e} {gq[i].imag:+.3e}   {abs(K[i]):.4e}  {aK[i]:+.3f}")
    # un passo di Sigma a kF (Sigma_up: partner dn = ks_dn; Sigma_dn: partner up = ks_up)
    sp._P["ks_dn"], sp._P["AS_dn"] = np.array([ku]), sp._prep_AS("dn", np.array([ku]))
    sp._P["ks_up"], sp._P["AS_up"] = np.array([kd]), sp._prep_AS("up", np.array([kd]))
    t1 = time.time()
    with sp._pool() as ex:
        ssu = np.array(list(ex.map(sp._sig_w, [("dn", j) for j in range(-1, WT.size)], chunksize=1))).T[0]
        ssd = np.array(list(ex.map(sp._sig_w, [("up", j) for j in range(-1, WT.size)], chunksize=1))).T[0]
    du, dd = ssu[1:] - ssu[0], ssd[1:] - ssd[0]
    print(f"   Sigma a kF in {time.time() - t1:.0f} s (variante in {time.time() - t0:.0f} s); un passo dallo stato:")
    print(riga_kf("up", WT, du.imag))
    print(riga_kf("dn", WT, dd.imag), flush=True)
    ris[var] = dict(K=K, gq=gq, du=du, dd=dd, g=info["g"], qstar=qm[imax])
    np.savez(OUT, od=OD, wt=WT, varianti=np.array(list(ris)), **{f"{k}|{c}": v[c] for k, v in ris.items() for c in v},
             du_in=tu["d"][:, NKT], dd_in=td["d"][:, NKT])
print(f"\nsalvato {OUT}")
