#!/usr/bin/env python3
"""Luttinger per specie sugli stati Matsubara: n_s / (mu_s / 4 pi) da n(k) = 1/2 + 1/pi int_0^inf dw Re G(k, iw).
kF = sqrt(mu) e' imposto dal ciclo (Sigma(kF, 0) sottratta): quello che resta da controllare e' la densita'.
Per k < K1 si integra n(k); oltre, coda C/(4 pi K1^2) con la stessa C per le due specie, presa dal maggioritario, perche' sul minoritario n(k) a k grande e' una differenza
di numeri grandi e la griglia non la regge.  R e W sono interpolate con Pchip in ln w e in k, separando i due lati di kF.
Taratura: stato pipeline contro densita' dai suoi cubi.
Uso (radice di SLIM): python3 test/integration_audit/schede/lutt2.py"""
import glob
import os

import numpy as np
from scipy.interpolate import PchipInterpolator

R = "out/report_20261103/mini_sct/"
K1 = float(os.environ.get("K1", "4.0"))


def griglia(kf, kmax):
    d = np.geomspace(1e-7, max(kf, kmax - kf), 2000)
    return np.unique(np.concatenate((kf - d[d < kf], [kf], kf + d[d < kmax - kf], np.linspace(1e-5, kmax, 1500))))


def in_k(kk, kt, y, kf):
    """y(kt) -> y(kk), con kF nodo: due Pchip separate, per non lisciare il ginocchio di Sigma(k) a kF."""
    out = np.empty(kk.size)
    j = int(np.argmin(np.abs(kt - kf)))
    a, b = kk <= kt[j], kk > kt[j]
    out[a] = PchipInterpolator(kt[:j + 1], y[:j + 1], extrapolate=True)(kk[a])
    out[b] = PchipInterpolator(kt[j:], y[j:], extrapolate=True)(kk[b])
    return out


def n_k(kk, kt, d, wt, mu, nf=3000):
    kf = np.sqrt(mu)
    lw = np.log(wt)
    lf = np.linspace(lw[0], lw[-1], nf)
    wf = np.exp(lf)
    Rr = np.array([in_k(kk, kt, d[a].real, kf) for a in range(wt.size)])
    Wr = np.array([in_k(kk, kt, -d[a].imag, kf) for a in range(wt.size)])
    Rf = PchipInterpolator(lw, Rr, axis=0)(lf)
    Wf = PchipInterpolator(lw, Wr, axis=0)(lf)
    out = np.empty(kk.size)
    for i in range(kk.size):
        E = kk[i] ** 2 - mu + Rf[:, i]
        G = wf + Wf[:, i]
        I = np.trapezoid(-E / (G * G + E * E) * wf, lf)
        lo = -np.sign(E[0]) * np.arctan(G[0] / max(abs(E[0]), 1e-300))
        hi = -np.sign(E[-1]) * (0.5 * np.pi - np.arctan(G[-1] / max(abs(E[-1]), 1e-300)))
        out[i] = 0.5 + (I + lo + hi) / np.pi
    return out


def specie(kt, d, wt, mu, C=None):
    kk = griglia(np.sqrt(mu), K1)
    nk = n_k(kk, kt, d, wt, mu)
    m = np.trapezoid(nk * kk, kk) / (2 * np.pi)
    C1 = nk[-1] * K1 ** 4
    return m, C1, kk, nk


def stato(z, P):
    mu, md = 1 + P, 1 - P
    mu_, Cu, *_ = specie(z["ku"], z["du"], z["wt"], mu)
    md_, Cd, *_ = specie(z["kd"], z["dd"], z["wt"], md)
    coda = Cu / (4 * np.pi * K1 ** 2)
    nu, nd = (mu_ + coda) / (mu / (4 * np.pi)), (md_ + coda) / (md / (4 * np.pi))
    return nu, nd, (nu * mu - nd * md) / (nu * mu + nd * md), Cu, Cd


def cubi(run, it, P):
    o = []
    for sp, mu in (("up", 1 + P), ("down", 1 - P)):
        c = np.load(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
        k, w, A = np.asarray(c["k"]), np.asarray(c["w"]), np.asarray(c["A"])
        occ = np.array([np.trapezoid(np.where(w[i] <= 0, A[i], 0.0), w[i]) for i in range(k.size)])
        o.append(np.trapezoid(occ * k, k) / (2 * np.pi) / (mu / (4 * np.pi)))
    return o


if __name__ == "__main__":
    print(f"taglio K1 = {K1}.  Atteso: n/n_libera = 1 entrambe")
    print(f"{'stato':34s}{'griglia':>9s}{'n_up':>8s}{'n_dn':>8s}{'P_eff':>8s}{'k^4 n up':>10s}{'k^4 n dn':>10s}")
    for nome, f, P in (("pipeline .75 v30L it8", R + "da_pipeline/pipe0.75_k8.npz", .75), ("pipeline .85", R + "da_pipeline/pipe0.85_k8.npz", .85), ("pipeline .75 delta 1e-4", R + "da_pipeline/pipe0.75d4_k8.npz", .75),
                       ("M0.20", R + "M0.20.npz", .20), ("M0.20f2", R + "M0.20f2.npz", .20), ("M0.40", R + "M0.40.npz", .40), ("M0.65", R + "M0.65.npz", .65), ("M0.70", R + "M0.70.npz", .70),
                       ("M0.75", R + "M0.75.npz", .75), ("M0.75p", R + "M0.75p.npz", .75), ("M0.75f2", R + "M0.75f2.npz", .75), ("M0.75f4", R + "M0.75f4.npz", .75), ("M0.75d4 (delta 1e-4)", R + "M0.75d4.npz", .75),
                       ("M0.80", R + "M0.80.npz", .80), ("M0.80f2", R + "M0.80f2.npz", .80), ("M0.85p", R + "M0.85p.npz", .85), ("M0.85f2", R + "M0.85f2.npz", .85),
                       ("M0.90f2", R + "M0.90f2.npz", .90), ("M0.95f2", R + "M0.95f2.npz", .95),
                       ("M0.20w", R + "M0.20w.npz", .20), ("M0.65w", R + "M0.65w.npz", .65), ("M0.70w", R + "M0.70w.npz", .70), ("M0.75w", R + "M0.75w.npz", .75), ("M0.80w", R + "M0.80w.npz", .80), ("M0.85w", R + "M0.85w.npz", .85), ("M0.90w", R + "M0.90w.npz", .90), ("M0.95w", R + "M0.95w.npz", .95),
                       ("M0.20d4w", R + "M0.20d4w.npz", .20), ("M0.75d4w", R + "M0.75d4w.npz", .75), ("M0.80d4w", R + "M0.80d4w.npz", .80)):
        if not os.path.exists(f):
            continue
        z = np.load(f)
        nu, nd, pe, Cu, Cd = stato(z, P)
        print(f"{nome:34s}{z['wt'].size:4d}x{z['ku'].size:<4d}{nu:8.3f}{nd:8.3f}{pe:8.3f}{Cu:10.3f}{Cd:10.3f}", flush=True)
    print("dai cubi, stessa quantita': ", end="")
    for run, it, P in (("P0p75_v30L", 8, .75), ("P0p75_d1e4", 35, .75)):
        a = cubi(run, it, P)
        print(f"{run} it{it} n_up {a[0]:.3f} n_dn {a[1]:.3f}  ", end="")
    print()
