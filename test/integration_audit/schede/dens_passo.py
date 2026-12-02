#!/usr/bin/env python3
"""Densita' dopo un passo (launch_passo.sh): quale manopola della ricetta w3 sposta n_s rispetto alla linea w.
Per ogni uscita passi/passo_<P>_<variante>.npz: n_up, n_dn (stimatore lutt2, K1 = 4) dello stato in uscita (W < 0 tagliato come nel ciclo),
meno quelli dello stato di partenza M<P>w; in fondo lo stato pipeline (pipe<P>_w) e lo stato w3 fermo, come riferimento.
Uso (radice di SLIM): python3 test/integration_audit/schede/dens_passo.py 0.70"""
import glob, os, sys
import numpy as np
P = float(sys.argv[1])
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit", "test/integration_audit/schede"]
import lutt2

R = "out/report_20261103/mini_sct/"
lutt2.K1 = 4.0


def n_di(z):
    nu, nd, *_ = lutt2.stato(z, P)
    return nu, nd


n0 = n_di(np.load(f"{R}M{P:.2f}w.npz"))
print(f"P {P}: partenza M{P:.2f}w  n_up {n0[0]:.4f}  n_dn {n0[1]:.4f}   (stimatore grezzo K1=4: conta la differenza, non il valore)")
for f in sorted(glob.glob(f"{R}passi/passo_{P:.2f}_*.npz")):
    c = np.load(f)
    z = dict(wt=c["wt"], ku=c["ku"], kd=c["kd"], du=c["gu"].real + 1j * np.minimum(c["gu"].imag, 0.0),
             dd=c["gd"].real + 1j * np.minimum(c["gd"].imag, 0.0))
    nu, nd = n_di(z)
    v = os.path.basename(f)[len(f"passo_{P:.2f}_"):-4]
    print(f"  un passo {v:10s}: n_up {nu:.4f} ({nu - n0[0]:+.4f})  n_dn {nd:.4f} ({nd - n0[1]:+.4f})   g ciclo {float(c['g']):+.4f}")
for nome, f in (("pipeline", f"{R}da_pipeline/pipe{P:.2f}_w.npz"), (f"M{P:.2f}w3 (fermo)", f"{R}M{P:.2f}w3.npz")):
    if os.path.exists(f):
        nu, nd = n_di(np.load(f))
        print(f"  {nome:19s}: n_up {nu:.4f} ({nu - n0[0]:+.4f})  n_dn {nd:.4f} ({nd - n0[1]:+.4f})")
