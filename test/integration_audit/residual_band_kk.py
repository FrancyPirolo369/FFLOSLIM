#!/usr/bin/env python3
"""Peso della KK a Omega = 0 di [ImDeltaPiResidual(Q) - ImDeltaPiResidual(Q0)] per banda di Omega (tabella di coppia).
Uso: python3 test/integration_audit/residual_band_kk.py PAIR_TABLE QFRACS(:) [Q0FRAC=0]"""
import sys

import numpy as np

t = np.load(sys.argv[1], allow_pickle=True)
q, w = t["q"], t["omega"]
qff = np.sqrt(float(t["mu_up"])) - np.sqrt(float(t["mu_dn"]))
i0 = int(np.argmin(np.abs(q - float(sys.argv[3] if len(sys.argv) > 3 else 0) * qff)))
iw = int(np.argmin(np.abs(w)))
edges = [-np.inf, -100, -10, -3, -1, -0.3, -0.1, -0.03, -0.01, -1e-3, 1e-3, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100, np.inf]
M = np.asarray(t["ImDeltaPiResidual"])
R = np.asarray(t["ReDeltaPiResidual"])[:, iw]
print(f"riferimento Q0 = {q[i0] / qff:.4f} qff;  bande:", " ".join(f"[{a:g},{b:g}]" for a, b in zip(edges[:-1], edges[1:])))
for f in sys.argv[2].split(":"):
    i = int(np.argmin(np.abs(q - float(f) * qff)))
    d = M[i] - M[i0]
    x = np.where(np.abs(w) > 1e-12, d / np.where(np.abs(w) > 1e-12, w, 1.0), 0.0)
    cell = 0.5 * (x[1:] + x[:-1]) * np.diff(w) / np.pi
    wc = 0.5 * (w[1:] + w[:-1])
    s = [cell[(wc > a) & (wc <= b)].sum() for a, b in zip(edges[:-1], edges[1:])]
    print(f"Q={q[i] / qff:.4f}  dReRes(0)={1e5 * (R[i] - R[i0]):+7.2f}  trapz tot {1e5 * sum(s):+7.2f} |",
          " ".join(f"{1e5 * v:+6.2f}" for v in s))
