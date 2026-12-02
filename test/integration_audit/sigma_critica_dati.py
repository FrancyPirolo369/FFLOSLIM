#!/usr/bin/env python3
"""-Im Sigma_dn(k_F, i omega) degli stati critici Matsubara (poliKL, ramo FFLO p 0.10-0.40) sui nodi WT del ciclo, con il fit
A omega^alfa nella finestra di 1.5 decadi a pendenza piu' costante sopra 1e-4 (come sigma_minoritario.fit_ffl).
Salva out/figure_prl_20261120/dati/sigma_critica.npz per figura_slide_sct.py.  Uso (da X_FFLO_SLIM)."""
import os
import sys

for k_, v_ in (("KR", "32"), ("NKT", "44"), ("WT_MAX", "2000"), ("NWT", "70"), ("QMAX", "60"), ("NQH", "20")):
    os.environ.setdefault(k_, v_)
sys.path[:0] = ["test", "test/integration_audit"]
_arg = sys.argv[1:]
sys.argv = sys.argv[:1]
import numpy as np                                                  # noqa: E402
import sct_poli as sp                                               # noqa: E402
import sct_radiale as sr                                            # noqa: E402
from sigma_minoritario import _finestra, _fit                       # noqa: E402

o = {}
for P in (0.10, 0.20, 0.30, 0.40):
    z = np.load(f"out/report_20261103/mini_sct/M{P:.2f}poliKL.npz")
    kd = np.sqrt(1 - P)
    st = sp.Stato(sr.riporta(z["wt"], z["kd"], z["dd"], z["d0d"], kd), kd)
    w, y = np.asarray(sp.WT), -st.Dl(sp.WT).imag
    a, b = _finestra(w, y)
    al, A = _fit(w, y, a, b)
    o[f"w_{P:.2f}"], o[f"y_{P:.2f}"] = w, y
    o[f"fit_{P:.2f}"] = np.array([al, A, a, b])
    print(f"P {P:.2f}: alfa {al:.3f}  finestra {a:.2e}-{b:.2e}")
np.savez("out/figure_prl_20261120/dati/sigma_critica.npz", **o)
