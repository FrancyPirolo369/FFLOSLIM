#!/usr/bin/env python3
"""Un passo del ciclo in Matsubara partito da uno stato della pipeline: W(kF) entrata, uscita e, se c'e', lo stato Matsubara convergente.
Uso: passo_tabella.py INGRESSO.npz PASSO.npz [SK.npz] [ALPHA]   (griglia in w uguale; se SK ha un'altra griglia si interpola in log)."""
import sys
import numpy as np

a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
m = np.load(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] != "-" else None
A = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
w = a["wt"]
n = a["ku"].size // 2


def kf(z, x):
    y = -z[x][:, z["ku"].size // 2].imag
    return np.exp(np.interp(np.log(w), np.log(z["wt"]), np.log(np.maximum(y, 1e-300))))


print("       w  | W_up entra     esce  esce/entra Mats/entra | W_dn entra     esce  esce/entra Mats/entra")
for j in range(w.size):
    if 3e-7 < w[j] < 3:
        l = []
        for x in ("du", "dd"):
            i = -a[x][j, n].imag
            o = (-b[x][j, n].imag - (1 - A) * i) / A
            t = float(kf(m, x)[j]) / i if m is not None else float("nan")
            l.append(f"{i:10.3e} {o:9.3e} {o / i:8.2f} {t:9.2f}")
        print(f"{w[j]:9.1e} | " + " | ".join(l))
