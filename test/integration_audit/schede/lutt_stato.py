#!/usr/bin/env python3
"""Luttinger per specie su uno stato D(k, iw) = Sigma(k, iw) - Sigma(kF, 0) (formato di sct_radiale), senza usare il ciclo.
n(k) = 1/2 + 1/pi int_0^inf dw Re G(k, iw),  G = 1/(i(w + W) - (k^2 - mu + R)),  D = R - iW;  n = int k dk n(k) / 2pi + coda C/(4 pi kmax^2).
Atteso per un punto fisso con kF = sqrt(mu): n_s / (mu_s / 4 pi) = 1.  Vale per il punto fisso, non per uno stato qualunque.
Uso (radice di SLIM): python3 test/integration_audit/schede/lutt_stato.py P STATO.npz [STATO2.npz ...]
Senza stati fa la prova col sistema libero."""
import sys
import numpy as np


def griglia_fine(kf, kmax):
    # fitta attorno a kF, dove n(k) ha il salto; il salto di una griglia lineare pesa come il passo
    d = np.geomspace(1e-7, max(kf, kmax - kf), 2500)
    k = np.concatenate((kf - d[d < kf], [kf], kf + d[d < kmax - kf], np.linspace(1e-6, kmax, 3000)))
    return np.unique(k)


def n_k(kk, kt, d, wt, mu, nf=4000):
    wf = np.geomspace(wt[0], wt[-1], nf)
    lw, lf = np.log(wt), np.log(wf)
    j = np.clip(np.searchsorted(lw, lf) - 1, 0, wt.size - 2)
    t = (lf - lw[j]) / (lw[j + 1] - lw[j])
    # k: lineare come nel ciclo; oltre i bordi vale il primo o l'ultimo valore
    R = np.array([np.interp(kk, kt, d[a].real) for a in range(wt.size)])
    W = np.array([np.interp(kk, kt, -d[a].imag) for a in range(wt.size)])
    out = np.empty(kk.size)
    for i in range(kk.size):
        xi = kk[i] ** 2 - mu
        E = xi + (1 - t) * R[j, i] + t * R[j + 1, i]
        Gm = wf + (1 - t) * W[j, i] + t * W[j + 1, i]
        I = np.trapezoid(-E / (Gm * Gm + E * E) * wf, lf)
        lo = -np.sign(E[0]) * np.arctan(Gm[0] / abs(E[0])) if E[0] != 0 else 0.0
        hi = -np.sign(E[-1]) * (0.5 * np.pi - np.arctan(Gm[-1] / max(abs(E[-1]), 1e-300)))
        out[i] = 0.5 + (I + lo + hi) / np.pi
    return out


def specie(kt, d, wt, mu):
    kf, kmax = np.sqrt(mu), kt[-1]
    kk = griglia_fine(kf, kmax)
    nk = n_k(kk, kt, d, wt, mu)
    m = np.trapezoid(nk * kk, kk) / (2 * np.pi)
    C = nk[-1] * kmax ** 4
    coda = C / (4 * np.pi * kmax ** 2)
    i = int(np.argmin(np.abs(kk - kf)))
    salto = nk[max(i - 3, 0)] - nk[min(i + 3, kk.size - 1)]
    return (m + coda) / (mu / (4 * np.pi)), coda / (mu / (4 * np.pi)), C, salto


def rapporto(P, z):
    mu, md = 1 + P, 1 - P
    ru, cu, Cu, su = specie(z["ku"], z["du"], z["wt"], mu)
    rd, cd, Cd, sd = specie(z["kd"], z["dd"], z["wt"], md)
    nu, nd = ru * mu, rd * md
    return ru, rd, (nu - nd) / (nu + nd), cu, cd, Cu, Cd, su, sd


if __name__ == "__main__":
    if len(sys.argv) < 3:
        wt = np.geomspace(1e-6, 200, 28)
        for P in (0.2, 0.75):
            k = lambda kf: np.concatenate((np.linspace(max(kf - 1, 0.01), kf, 17), kf + np.geomspace(.01, 8, 16)))
            ku, kd = k(np.sqrt(1 + P)), k(np.sqrt(1 - P))
            z = dict(wt=wt, ku=ku, kd=kd, du=np.zeros((28, 33), complex), dd=np.zeros((28, 33), complex))
            print(f"libero P {P}: n_up/libero, n_dn/libero, P_eff, code, C, salti:", rapporto(P, z))
        sys.exit()
    P = float(sys.argv[1])
    print(f"P {P}   n_up/lib  n_dn/lib    P_eff   coda up  coda dn   C_up    C_dn   salto_up salto_dn   stato")
    for f in sys.argv[2:]:
        z = np.load(f)
        ru, rd, pe, cu, cd, Cu, Cd, su, sd = rapporto(P, z)
        print(f"        {ru:8.4f}  {rd:8.4f}  {pe:7.4f}  {cu:7.4f}  {cd:7.4f}  {Cu:6.3f}  {Cd:6.3f}  {su:7.4f}  {sd:7.4f}   {f.split('/')[-1]}", flush=True)
