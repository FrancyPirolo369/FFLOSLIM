#!/usr/bin/env python3
"""Seme per una P nuova da uno stato Matsubara a P vicina: stesse D(k, iw) per indice, cioe' alla stessa distanza (relativa) da kF,
griglie in k rifatte sul kF nuovo.  Solo per partire: il ciclo poi si sistema da se'.
Uso (radice di SLIM, NKT e KR come sul cluster): seme_p.py STATO.npz P_NUOVA USCITA.npz"""
import sys
import numpy as np
A = sys.argv[:]
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit"]
import sct_radiale as s

z = np.load(A[1])
P = float(A[2])
ku, kd = s.griglia_k(np.sqrt(1 + P)), s.griglia_k(np.sqrt(1 - P))
assert ku.size == z["ku"].size and kd.size == z["kd"].size, "NKT diverso da quello dello stato"
o = {k: z[k] for k in z.files}
o["ku"], o["kd"] = ku, kd
np.savez(A[3], **o)
print(f"seme P {P}: kF_up {np.sqrt(1 + P):.4f} kF_dn {np.sqrt(1 - P):.4f}, D(kF) prese da {A[1]}; R_dn(kF, 200) {o['dd'][-1, s.NKT].real:.1f}")
