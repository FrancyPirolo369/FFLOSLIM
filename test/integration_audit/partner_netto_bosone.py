#!/usr/bin/env python3
"""Complemento di partner_netto.py: il bosone dello stesso stato (Gamma come nel ciclo, tabella in cache).
K(O) = int Q dQ/(2 pi) Gamma(Q, iO) su finestre in Q (le celle di _sig_w, senza partner) e suo esponente locale: anello con
smorzamento lineare -> K ~ O^-1/2 -> Sigma ~ w^1/2.  Gamma^-1(Q*, iO) - statico al pin (coefficiente gamma) e cupola h:
O_anello = h / |gamma| = frequenza sopra la quale la parte dinamica supera l'altezza della cupola (l'anello non e' piu' un minimo
quadratico isolato).  Salva bosone_<stato>.npz per la figura."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import mini_sct as m
import sct_radiale as sr
import sct_poli as sp

P = float(os.environ.get("P", "0.40"))
mu, md = 1 + P, 1 - P
ku, kd = np.sqrt(mu), np.sqrt(md)
qff = ku - kd
z = np.load(os.environ["STATO"])
tu, td = sp.carica_stato(z, ku, kd)
c = np.load(os.environ["TAB"])
m.DELTA = float(os.environ["DELTA"])
info = sp.parte_gamma(tu, td, P, "max", tab=c["tab"])
qm, imax = sp._P["qm"], sp._P["imax"]
OD = np.geomspace(1e-11, 1.0, 67)
G = sp._gi_vec(OD)
Cl = sp._celle(G)
Qm = 0.5 * (qm[:-1] + qm[1:])
h = info["cupola"] * 1e-5
dyn = G[:, imax] - sp._P["ginv"][imax, 0].real
gam = np.abs(dyn) / OD
out = dict(od=OD, dyn=dyn, h=h, qs=qm[imax] / qff)
print(f"P {P}: Q*/Q_FF {qm[imax] / qff:.4f}, cupola h {h:.3e}, delta {m.DELTA:.0e}")
print("   O        |Gamma^-1(Q*,iO)-stat|  /O    esp.   K(0.5-2 Q_FF) esp.   K(anello 1.01-1.06) esp.   K(Q_FF +-0.5%) esp.")
fin = {"tutto": (0.5, 2.0), "anello": (1.01, 1.06), "qff": (0.995, 1.005)}
for nome, (a, b) in fin.items():
    sel = (Qm > a * qff) & (Qm < b * qff)
    out["K_" + nome] = (Cl[:, sel] * (Qm[sel] / (2 * np.pi))[None, :]).sum(axis=1)
e = lambda y: np.gradient(np.log(np.abs(y)), np.log(OD))
for i in range(0, OD.size, 6):
    print(f"   {OD[i]:.0e}  {abs(dyn[i]):.3e} {gam[i]:7.3f} {e(dyn)[i]:5.2f}   " +
          "   ".join(f"{abs(out['K_' + n][i]):.3e} {e(out['K_' + n])[i]:+5.2f}" for n in fin))
j = int(np.argmin(np.abs(np.abs(dyn) - h)))
print(f"   |parte dinamica| = h a O_anello ~ {OD[j]:.1e}")
out["o_anello"] = OD[j]
np.savez(os.environ["OUT"], **out)
