#!/usr/bin/env python3
"""Seme con smorzamento piccolo a bassa energia (4 nov 2026): esiste una soluzione autoconsistente con linee strette e massimo vicino a Q_FF,
come sembrava lo stato FINAL2 (smorzamento 7-12 volte piu' piccolo fino a w ~ 1e-2), le cui cube non esistono piu'?
Dalle ultime cube di una run: ImS -> f(|w|) ImS sulle righe k <= K_MAX, f = F0 per |w| <= WC, rampa logaritmica fino a 1 a |w| = WTOP;
ReS corretta con la KK della differenza, sigma0 riportata perche' la superficie di Fermi resti a kF, A ricostruita con Dyson.
Uso (da test/): python3 seme_stretto.py RUN TAG [F0 WC WTOP]    es. P0p20_L6tT stretto  ->  ../out/P0p20_stretto/iter000/next_cubes
Env BASE (default ../out) per leggere e scrivere altrove."""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fflo.kramers_kronig import kk_re_pv_linear

K_MAX = 8.0


def fattore(w, f0, wc, wtop):
    a = np.abs(w)
    t = np.clip((np.log(np.maximum(a, 1e-300)) - np.log(wc)) / (np.log(wtop) - np.log(wc)), 0.0, 1.0)
    return np.exp(np.log(f0) * (1.0 - t))


def riscrivi(path, spin, out, f0, wc, wtop):
    z = np.load(path, allow_pickle=True)
    c = {k: z[k] for k in z.files}
    k, W, R, I = np.asarray(c["k"], float), np.array(c["w"], float), np.array(c["ReS"], float), np.array(c["ImS"], float)
    mu = float(c["mu_up"]) if spin == "up" else float(c["mu_dn"])
    kf = np.sqrt(float(c["mass"]) * mu)
    ik = int(np.argmin(np.abs(k - kf)))
    d0 = 0.0
    for i in np.flatnonzero(k <= K_MAX):
        u, iu = np.unique(W[i], return_index=True)     # righe di lunghezza uguale: nodi finali ripetuti
        dim = I[i][iu] * (fattore(u, f0, wc, wtop) - 1.0)
        dre = kk_re_pv_linear(u, dim)
        R[i] = R[i] + np.interp(W[i], u, dre)
        I[i] = I[i] * fattore(W[i], f0, wc, wtop)
        if i == ik:
            d0 = float(np.interp(0.0, u, dre))
    s0 = float(c["sigma0"]) + d0
    xi = (k ** 2 / float(c["mass"]) - mu)[:, None]
    g = 1.0 / (W - xi - (R - s0) - 1j * I + 1j * float(c["eta"]))
    c.update(ReS=R, ImS=I, sigma0=np.array(s0), A=-g.imag / np.pi)
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, f"A_komega_spin{spin}_iter000.npz")
    np.savez(dst, **c)
    print(f"  {dst}: sigma0 {float(z['sigma0']):+.5f} -> {s0:+.5f}")


def main():
    run, tag = sys.argv[1], sys.argv[2]
    f0, wc, wtop = (float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.1, 0.01, 1.0)
    base = os.environ.get("BASE", "../out")
    nc = sorted(n for n in glob.glob(f"{base}/{run}/iter*/next_cubes") if glob.glob(n + "/A_komega_spinup_*.npz") and glob.glob(n + "/A_komega_spindown_*.npz"))[-1]
    out = f"{base}/{run.split('_')[0]}_{tag}/iter000/next_cubes"
    print(f"da {nc}: f = {f0} fino a |w| = {wc}, rampa fino a {wtop}")
    for spin, name in (("up", "spinup"), ("down", "spindown")):
        riscrivi(glob.glob(f"{nc}/A_komega_{name}_*.npz")[0], spin, out, f0, wc, wtop)


if __name__ == "__main__":
    main()
