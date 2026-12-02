#!/usr/bin/env python3
"""Confronto fra pair table costruite sulle stesse righe Q con impostazioni diverse della bolla (23 nov 2026):
per ogni riga, scarto massimo relativo di ImPiNum (dove |ImPi| > 1e-5 del massimo della riga), scarto di ReGamma^-1(Q, 0) e scarto
massimo di ReGamma^-1(Q, Omega) per |Omega| <= 10 (in 1e-6, delta della linea critica = 1e-6).
Uso (radice di SLIM): python3 test/integration_audit/confronta_tabelle.py RIFERIMENTO.npz NOME:ALTRA.npz [...]"""
import sys

import numpy as np

ref = np.load(sys.argv[1], allow_pickle=True)
qff = float(np.sqrt(ref["mu_up"]) - np.sqrt(ref["mu_dn"])) if "mu_up" in ref.files else 1.0
w = ref["omega"]
j0 = int(np.argmin(np.abs(w)))
basso = np.abs(w) <= 10.0
for arg in sys.argv[2:]:
    nome, f = arg.split(":")
    t = np.load(f, allow_pickle=True)
    print(f"== {nome}")
    for i, qv in enumerate(ref["q"]):
        k = int(np.argmin(np.abs(t["q"] - qv)))
        if abs(t["q"][k] - qv) > 1e-9 * max(1.0, qv) or t["omega"].shape != w.shape:
            continue
        a, b = ref["ImPiNum"][i], t["ImPiNum"][k]
        sel = np.abs(a) > 1e-5 * np.max(np.abs(a))
        rim = np.max(np.abs(b[sel] / a[sel] - 1)) if sel.any() else 0.0
        dre0 = 1e6 * (t["ReInvGamma"][k, j0] - ref["ReInvGamma"][i, j0])
        dre = 1e6 * np.max(np.abs(t["ReInvGamma"][k, basso] - ref["ReInvGamma"][i, basso]))
        print(f"  Q/qff {qv / qff:8.4f}: ImPi max|rel| {rim:.2e}   dReG^-1(Q,0) {dre0:+8.2f}e-6   max|dReG^-1| a |Omega|<=10 {dre:8.2f}e-6")
