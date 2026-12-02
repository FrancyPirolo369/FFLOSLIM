#!/usr/bin/env python3
"""-Im Sigma_dn(k_F, i omega) a coupling fisso g_c(0.40) = 0.0952 (ricetta poliD_nw1120_v1), come la figura MSCT della
presentazione (fig_sigma_scaling_top): stato critico M0.40poliKLn1120 (p_c = 0.40) e stato normale M0.60poliD6p42em4
(p - p_c = 0.20, d* verificato).  Il resto del seme di Lorentziane degli stati poliD e' tolto come in funzioni_poliD.carica.
Fit nella finestra di riferimento 1e-4..1e-3.  Salva out/figure_prl_20261120/dati/sigma_msctstile.npz.  Uso (da X_FFLO_SLIM)."""
import os
import re
import sys

for k_, v_ in dict(KR="32", NKT="44", QMAX="60", NQH="20", WT_MAX="2000", NWT="70").items():
    os.environ.setdefault(k_, v_)
sys.path[:0] = ["test", "test/integration_audit"]
sys.argv = sys.argv[:1]
import numpy as np                                                  # noqa: E402
import sct_poli as sp                                               # noqa: E402
import sct_radiale as sr                                            # noqa: E402

ETA = float(os.environ.get("SEME_ETA", "0.05"))
R = "out/report_20261103/mini_sct"


def resto_seme(wt, d):
    y = -d.imag
    a = y[0] - (y[1] - y[0]) * wt[0] / (wt[1] - wt[0])
    return float(np.median(a))


def sigma_dn(nome, P):
    z = np.load(f"{R}/{nome}.npz")
    du, dd, d0d = z["du"], z["dd"], z["d0d"]
    if re.match(r"M[\d.]+poliD", nome):
        a = 0.5 * (resto_seme(z["wt"], du) + resto_seme(z["wt"], dd))
        c = a / ETA
        dd, d0d = (dd + 1j * a) / (1 - c), d0d / (1 - c)
        print(f"{nome}: resto del seme {a:.2e} (c {c:.2e}) tolto")
    kd = np.sqrt(1 - P)
    st = sp.Stato(sr.riporta(z["wt"], z["kd"], dd, d0d, kd), kd)
    w = np.asarray(sp.WT)
    return w, -st.Dl(w).imag


o = {}
for chiave, nome, P in (("crit", "M0.40poliKLn1120", 0.40), ("norm", "M0.60poliD6p42em4", 0.60)):
    w, y = sigma_dn(nome, P)
    m = (w >= 1e-4) & (w <= 1e-3)
    al, lnA = np.polyfit(np.log(w[m]), np.log(y[m]), 1)
    o[f"w_{chiave}"], o[f"y_{chiave}"], o[f"fit_{chiave}"] = w, y, np.array([al, np.exp(lnA)])
    e = np.gradient(np.log(y), np.log(w))
    print(f"{chiave} {nome}: alfa(1e-4..1e-3) {al:.3f}; pendenza locale a 1e-4/1e-3/1e-2/1e-1: "
          + " ".join(f"{np.interp(np.log(x), np.log(w), e):.2f}" for x in (1e-4, 1e-3, 1e-2, 1e-1)))
np.savez("out/figure_prl_20261120/dati/sigma_msctstile.npz", **o)
