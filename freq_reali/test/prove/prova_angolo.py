#!/usr/bin/env python3
"""Prova isolata dell'integrale angolare della bolla (16 nov 2026, freq_reali).
Domanda: l'integrale int_0^{2pi} dphi A_dn(|Q - p|, nu) fatto con la geometria del motore (build_phipanel_geometry_cache con i
nodi del partner spaziati in energia) e' una funzione LISCIA di Q?  Nella tabella di coppia a P = 0.30 ImPi(Q, Omega) ha un dente
di sega in Q di periodo ~0.003 e ampiezza relativa ~4e-3, che la KK porta sulla riga statica come gradini di ~2e-5 (delta = 1e-6).
Qui: A_dn = lorentziana del modello QP della cuba (stessi k, E, G che usa il motore per mettere i nodi), p = kF_up + dp, e si
confronta con un integrale di riferimento (Gauss-Legendre fitto a pannelli sugli stessi nodi).
Uso (da freq_reali): python3 test/prove/prova_angolo.py CUBA_DN [regola]     regola = IMPI_PHI_PK_GL (vuoto o 0 = trapezio del motore)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from fflo.qp_cube import qp_model_from_cube                    # noqa: E402
from fflo.adn_phi import build_phipanel_geometry_cache, partner_energy_k_nodes   # noqa: E402

cuba = sys.argv[1]
if len(sys.argv) > 2:
    os.environ["IMPI_PHI_PK_GL"] = sys.argv[2]
m = qp_model_from_cube(cuba)
k, E, G = m["k"], m["E"], m["G"]
gf = float(os.environ.get("GFLOOR", "1e-5"))
step = float(os.environ.get("STEP", "0.125"))
pk = partner_energy_k_nodes(k, E, np.maximum(G, gf), g_ref=gf, step=step, e_max=0.5, dk_max=0.05)
mu_up, mu_dn = 1.3, 0.7
kfu, kfd = np.sqrt(mu_up), np.sqrt(mu_dn)
kax = np.linspace(0.0, 6.0, 600001)


def A(kk, nu):
    e = np.interp(kk, k, E)
    g = np.maximum(np.interp(kk, k, G), gf)
    return g / np.pi / ((nu - e) ** 2 + g * g)


def motore(p, Q, nu):
    ch, _, _ = build_phipanel_geometry_cache(kax, np.array([p]), q_value=Q, routing="difference", n_phi_panel=10,
                                             k_features=[kfu, kfd], partner_k_nodes=pk, k_feature_n_local=21)
    tot = 0.0
    for ki0, ki1, tk, kin, w in ch:
        kn = kax[ki0] * (1 - tk[..., 0]) + kax[ki1] * tk[..., 0]
        tot += float(np.sum(np.where(kin[..., 0], w[..., 0] * A(kn, nu), 0.0)))
    return tot


def riferimento(p, Q, nu):
    kk = pk[(pk > abs(p - Q)) & (pk < p + Q)]
    c = (p * p + Q * Q - kk * kk) / (2 * p * Q)
    ph = np.unique(np.concatenate(([0.0, np.pi], np.arccos(np.clip(c, -1, 1)))))
    x, w = np.polynomial.legendre.leggauss(12)
    tot = 0.0
    for a, b in zip(ph[:-1], ph[1:]):
        # sottopannelli: il primo e l'ultimo tratto hanno lo jacobiano singolare, li divido ancora
        for a2, b2 in zip(np.linspace(a, b, 5)[:-1], np.linspace(a, b, 5)[1:]):
            phi = 0.5 * (a2 + b2) + 0.5 * (b2 - a2) * x
            kn = np.sqrt(p * p + Q * Q - 2 * p * Q * np.cos(phi))
            tot += 2 * 0.5 * (b2 - a2) * float(np.sum(w * A(kn, nu)))
    return tot


print(f"nodi del partner: {pk.size}, passo vicino a kF_dn - 0.015: {np.diff(pk)[np.argmin(np.abs(pk - (kfd - 0.015)))]:.2e}")
Qs = np.arange(0.3160, 0.3222, 0.0002)
for dp, nu in ((0.0, 0.03), (0.0, -0.01), (0.01, 0.03), (0.0, 0.07)):
    p = kfu + dp
    r = np.array([motore(p, Q, nu) / riferimento(p, Q, nu) - 1 for Q in Qs])
    print(f"p = kF_up {dp:+.3f}, nu = {nu:+.3f}: errore relativo  max {np.max(np.abs(r)):.2e}  salto massimo fra Q vicine {np.max(np.abs(np.diff(r))):.2e}")
    print("   1e4 err: " + " ".join(f"{1e4 * v:+.1f}" for v in r))
