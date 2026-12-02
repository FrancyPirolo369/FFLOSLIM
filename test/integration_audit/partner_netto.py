#!/usr/bin/env python3
"""Prova (26 nov 2026): perche' -Im Sigma_up(kF, iw) a P = 0.40 non va come w^(1/2) (esponente 0.36-0.42), mentre il minoritario si'.
Ipotesi: la radice dei punti caldi (anello Q* > Q_FF che taglia le superfici di Fermi) richiede un partner netto sulla scala
dell'incrocio, |Sigma_partner(w)| << v_partner (Q* - Q_FF); per Sigma_up il partner e' il minoritario, molto piu' smorzato.
Prova: Gamma FISSA (stato M0.40poliIR1em9, tabella della bolla in cache, parte_gamma come nel ciclo), un passo di Sigma a kF con il
partner vestito a meta': D_partner -> s D_partner (parte reale e immaginaria, tutti i k), s = 1 (controllo: deve ridare lo stato),
0.1, 0.01 (partner piu' netto) e 3 (piu' smorzato).  Attesa se l'ipotesi regge: l'esponente va a 1/2 dove s W_partner/(v dQ) << 1 e
scende ancora con s = 3.  Uso (da X_FFLO_SLIM): bash out/integration_audit/delta0/lancia_partner.sh"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import mini_sct as m
import sct_radiale as sr
import sct_poli as sp

P = float(os.environ.get("P", "0.40"))
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
NKT = sr.NKT
WT = sp.WT
OUT = os.environ["OUT"]
SS = [float(x) for x in os.environ.get("SCALE", "1 0.1 0.01 3").split()]

z = np.load(os.environ["STATO"])
tu, td = sp.carica_stato(z, ku, kd)
c = np.load(os.environ["TAB"])
tab = c["tab"]
q = np.unique(m.righe_q(mu, md))
assert tab.shape == (q.size, m.OMG.size) and np.allclose(c["omg"], m.OMG) and np.allclose(c["q"], q), "cache di un'altra griglia"
m.DELTA = float(os.environ["DELTA"])
t0 = time.time()
info = sp.parte_gamma(tu, td, P, "max", tab=tab)
qs = float(sp._P["qm"][sp._P["imax"]])
dq = qs - qff
print(f"P {P}, stato {os.environ['STATO']}, delta {m.DELTA:.0e}: Q*/Q_FF {qs / qff:.5f}, dQ {dq:.3e}, g {info['g']:+.5f} "
      f"(Gamma in {time.time() - t0:.0f} s)", flush=True)
v = {"up": 2 * ku, "dn": 2 * kd}
W_in = {"up": -tu["d"][:, NKT].imag, "dn": -td["d"][:, NKT].imag}


def scala(t, s):
    return dict(t, d=s * t["d"], d0=s * t["d0"])


ris = {}
for s in SS:
    t1 = time.time()
    for spec, t, kf, kfp in (("dn", td, kd, ku), ("up", tu, ku, kd)):     # partner spec della specie con kF = kfp
        st = sp.Stato(scala(t, s), kf)
        sp._P[spec] = st
        sp._P["S_" + spec] = sp._tab_S(st)
        sp._P["ks_" + spec] = np.array([kfp])
        sp._P["AS_" + spec] = sp._prep_AS(spec, sp._P["ks_" + spec])
    with sp._pool() as ex:
        ssu = np.array(list(ex.map(sp._sig_w, [("dn", j) for j in range(-1, WT.size)], chunksize=1))).T[0]
        ssd = np.array(list(ex.map(sp._sig_w, [("up", j) for j in range(-1, WT.size)], chunksize=1))).T[0]
    ris[s] = dict(up=-(ssu[1:] - ssu[0]).imag, dn=-(ssd[1:] - ssd[0]).imag)
    print(f"  s = {s:g}: Sigma a kF in {time.time() - t1:.0f} s", flush=True)
    np.savez(OUT, wt=WT, scale=np.array(list(ris)), qs=qs, qff=qff, w_in_up=W_in["up"], w_in_dn=W_in["dn"],
             **{f"{k}|{sp_}": r[sp_] for k, r in ris.items() for sp_ in ("up", "dn")})

# esponente locale su griglia fine (log-log lineare fra i nodi, retta mobile +-0.25 decadi)
WF = np.geomspace(WT[0], WT[-1], 600)
G = np.array([1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])


def esp(w, y):
    yf = np.exp(np.interp(np.log(WF), np.log(w), np.log(np.maximum(y, 1e-300))))
    lw, ly = np.log10(WF), np.log10(yf)
    a = np.full(WF.size, np.nan)
    for i, x in enumerate(lw):
        mm = np.abs(lw - x) <= 0.25
        a[i] = np.polyfit(lw[mm], ly[mm], 1)[0]
    return np.interp(np.log(G), np.log(WF), a)


print("\nesponente locale di W_s(kF, iw) = -Im Sigma_s(kF, iw) dopo UN passo, partner vestito con s D_partner")
print("   w                       " + " ".join(f"{g:7.0e}" for g in G))
for spec, part in (("up", "dn"), ("dn", "up")):
    print(f"  Sigma_{spec} (partner {part}):")
    print(f"     stato d'ingresso      " + " ".join(f"{x:7.2f}" for x in esp(WT, W_in[spec])))
    for s in SS:
        print(f"     s = {s:<5g}             " + " ".join(f"{x:7.2f}" for x in esp(WT, ris[s][spec])))
        r = s * np.interp(np.log(G), np.log(WT), W_in[part]) / (v[part] * dq)
        print(f"       s W_{part}/(v_{part} dQ)  " + " ".join(f"{x:7.2g}" for x in r))
print(f"\nsalvato {OUT}  (tempo totale {time.time() - t0:.0f} s)")
