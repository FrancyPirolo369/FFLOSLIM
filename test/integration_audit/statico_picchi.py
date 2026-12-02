#!/usr/bin/env python3
"""ReGamma^-1(Q, 0) di tabelle di prova (righe --q-probe sulla cuba 17 di P0p70_dfixg) contro l'esatto statico sulle stesse cube
(Codex, audit_pair018_static_20261120.npz: static_gamma.py, Lambda 8/12/16 estrapolato, 80 nodi per decade) e contro la tabella
di produzione iter018, con g alla d della run (23 nov 2026).
Uso (radice di SLIM): python3 test/integration_audit/statico_picchi.py NOME:PAIR_TABLE.npz [...]"""
import sys

import numpy as np

D = "out/integration_audit/diagnosi_pair018_20261120"
ex = np.load(f"{D}/audit_pair018_static_20261120.npz")
prod = np.load("out/cluster/P0p70_dfixg/iter018/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
qff, dist = float(ex["qff"]), 1.976357e-3
g = lambda v: -4 * np.pi * (v + dist) - 0.5 * np.log(2.0)
tabs = [("produzione", prod)] + [(a.split(":")[0], np.load(a.split(":")[1], allow_pickle=True)) for a in sys.argv[1:]]
ultima = tabs[-1][1]
print("ReGamma^-1(Q, 0) - esatto  [1e-3]   (g = -4pi(ReGamma^-1 + d) - ln2/2 a quella Q)")
print(f"{'Q/qff':>8s} {'esatto':>10s} " + " ".join(f"{n:>14s}" for n, _ in tabs) + "   g esatto  " + "  ".join(f"g {n}" for n, _ in tabs))
for qv in ultima["q"]:
    i = int(np.argmin(abs(ex["q"] - qv)))
    if abs(ex["q"][i] - qv) > 1e-9 * max(1, qv):
        continue
    e = float(ex["re_inv_exact"][i])
    vals = []
    for _, t in tabs:
        j = int(np.argmin(abs(t["q"] - qv)))
        vals.append(float(t["ReInvGamma"][j, int(np.argmin(abs(t["omega"])))]) if abs(t["q"][j] - qv) < 1e-9 * max(1, qv) else np.nan)
    print(f"{qv / qff:8.5f} {e:+10.6f} " + " ".join(f"{1e3 * (v - e):+14.3f}" for v in vals)
          + f"   {g(e):+.4f}   " + "  ".join(f"{g(v):+.4f}" for v in vals))
