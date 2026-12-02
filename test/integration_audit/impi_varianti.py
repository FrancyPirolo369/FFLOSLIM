#!/usr/bin/env python3
"""ImPi di una o piu' tabelle di prova (run_test --q-probe --stop-after-pair sulla cuba 17 di P0p70_dfixg) contro la ImPi adattiva
(impi_qff_rf018.py, quadrature fini) e contro la tabella di produzione iter018, alle stesse (Q, Omega) (20 nov 2026).
Uso (radice di SLIM): python3 test/integration_audit/impi_varianti.py NOME:PAIR_TABLE.npz [...]"""
import sys

import numpy as np

b = np.load("out/integration_audit/diagnosi_pair018_20261120/impi_qff_P0p70_dfixg_it018_fine.npz")
prod = np.load("out/cluster/P0p70_dfixg/iter018/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
qff = float(b["qff"])
tabs = [("produzione", prod)] + [(a.split(":")[0], np.load(a.split(":")[1], allow_pickle=True)) for a in sys.argv[1:]]
print("rapporto ImPi tabella / adattiva fine")
print(f"{'':12s} {'Q/qff':>8s} " + " ".join(f"{w:>+8.4f}" for w in b["omega"]))
for i, qv in enumerate(b["q"]):
    if not (0.95 < qv / qff < 1.05):
        continue
    for nome, t in tabs:
        iq = int(np.argmin(abs(t["q"] - qv)))
        if abs(t["q"][iq] - qv) > 1e-9 * max(1.0, qv):
            continue
        r = [t["ImPiNum"][iq, int(np.argmin(abs(t["omega"] - w)))] / b["adattiva"][i, k] for k, w in enumerate(b["omega"])]
        print(f"{nome:12s} {qv / qff:8.5f} " + " ".join(f"{x:8.3f}" for x in r))
