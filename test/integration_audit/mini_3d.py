#!/usr/bin/env python3
"""Bolla in 3D in Matsubara a T = 0, e = k^2 (m = 1/2), Sigma(iw) senza k.
B(z1, z2) = int d3k/(2pi)^3 1/[(k^2 - z1)((Q-k)^2 - z2)] = (i/(8 pi Q)) ln[(s1 + s2 + Q)/(s1 + s2 - Q)], s = sqrt(z), Im s > 0.
Pi(Q, iO) = int dw/2pi B(mu1 - R + i(w + W), mu2 - R - i(nu~)), nu = O - w; finestra |w| < WMAX, solo differenze."""
import numpy as np


def s_(z):
    s = np.sqrt(z + 0j)
    return np.where(s.imag < 0, -s, s)


def B(z1, z2, Q):
    a = s_(z1) + s_(z2)
    return 1j / (8 * np.pi * Q) * np.log((a + Q) / (a - Q))


def pi0(Q, mu, md, W=None, n=4000, wmax=4000.0):
    """Pi(Q, 0): integrale su w > 0 (Re pari)."""
    w = np.geomspace(1e-11, wmax, n)
    Wv = 0 * w if W is None else W(w)
    a = w + Wv
    # G1 = 1/(i a - xi1) -> z1 = mu + i a; G2(-w) = 1/(-i a - xi2) -> z2 = mu - i a; prodotto = 1/[(xi1 - i a)(xi2 + i a)]
    return np.trapezoid(B(mu + 1j * a, md - 1j * a, Q).real, w) / np.pi


def picco(mu, md, W=None):
    qf = np.sqrt(mu) - np.sqrt(md)
    xs = np.concatenate((np.linspace(0.9, 1.5, 241), [1.0]))
    xs = np.unique(xs)
    y = np.array([pi0(x * qf, mu, md, W) for x in xs])
    i = int(np.argmax(y))
    if 0 < i < xs.size - 1:
        c = np.polyfit(xs[i - 1:i + 2], y[i - 1:i + 2], 2)
        return -c[1] / (2 * c[0]), y
    return xs[i], y


if __name__ == "__main__":
    # controllo di B contro quadratura diretta
    from scipy.integrate import dblquad
    z1, z2, Q = 1.2 + 0.3j, 0.8 - 0.2j, 0.5
    f = lambda c, k, part: getattr(k * k / (4 * np.pi ** 2) / ((k * k - z1) * (k * k - 2 * k * Q * c + Q * Q - z2)), part)
    re = dblquad(lambda c, k: f(c, k, "real"), 0, 60, -1, 1, epsabs=1e-7)[0]
    im = dblquad(lambda c, k: f(c, k, "imag"), 0, 60, -1, 1, epsabs=1e-7)[0]
    print(f"B chiusa {complex(B(z1, z2, Q)):.6f}  quadratura {complex(re, im):.6f} (coda oltre k=60 ~ {1/(4*np.pi**2*60):.1e})")
    print("Q*/(kF_up - kF_dn), bolla libera, limite BCS atteso 1.1997")
    for P in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        x, _ = picco(1 + P, 1 - P)
        print(f"  (mu_up-mu_dn)/(mu_up+mu_dn) = {P:.3f}: Q*/dk = {x:.4f}", flush=True)
