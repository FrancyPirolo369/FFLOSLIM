#!/usr/bin/env python3
"""test/static_gamma.py con lo smorzamento a bassa energia tolto: ImSigma(k, w) * w^2 / (w^2 + WC^2) su ogni riga.
La parte reale segue dalla KK ed e' spostata di una costante per riga, cosi' che ReSigma(k, i0+) resti quella della
cuba (le superfici di Fermi non si muovono).  Separa lo smussamento della cuspide FFLO dovuto allo smorzamento vicino
a w = 0 (ImSigma(kF, w) ~ |w|^(2/3)) da quello del fondo incoerente largo.
Uso (dalla radice di SLIM): IMCUT_WC=0.01 python3 test/integration_audit/static_gamma_imcut.py run CUBEDIR [opzioni]"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "test"))
import static_gamma as sg  # noqa: E402

WC = float(os.environ["IMCUT_WC"])
SPIN = os.environ.get("IMCUT_SPIN", "both")   # both | up | dn: taglio su un solo spin (3 nov: basta un cerchio netto?)
_orig = sg.sigma_iw_rows
_chiamate = []


def _cut(w_rows, ims_rows, iw, chunk=8):
    _chiamate.append(None)                       # static_gamma chiama prima lo spin up, poi il dn
    if SPIN != "both" and SPIN != ("up", "dn")[min(len(_chiamate), 2) - 1]:
        return _orig(w_rows, ims_rows, iw, chunk)
    old = _orig(w_rows, ims_rows, iw, chunk)
    new = _orig(w_rows, ims_rows * (w_rows ** 2 / (w_rows ** 2 + WC ** 2)), iw, chunk)
    return new - (new.real[:, :1] - old.real[:, :1])


sg.sigma_iw_rows = _cut
print(f"[imcut] ImSigma * w^2 / (w^2 + {WC:g}^2), spin {SPIN}", flush=True)
sys.exit(sg.main(sys.argv[1:]))
