#!/usr/bin/env python3
"""Absolute free/vacuum counterterm check; no pin or dressed-state iteration.

For eps_k=k^2, the vacuum bubble at Q=0, mu_up=mu_down=-EB/2
has radial integral atan(w/(EB/2))/(4*pi*w). Integrate with the
same frequency nodes as the production free reference, independently of
hbes and chi_libero. Compare its counterterm with fr-s0.
This checks the absolute reference, NOT the dressed bubble's UV tail.
"""
import numpy as np
import sct_poli as sp


def main():
    print("P WMAX NW s0-minus-exact Gamma_code-minus-vacsub g_code-minus-vacsub")
    for P in (0.42, 0.45, 0.70, 0.80, 0.90):
        qff = np.sqrt(1+P)-np.sqrt(1-P)
        # Exact free normal-state threshold at Q_FF: EB_c = Q_FF^2/2.
        exact_s0 = -np.log(qff*qff/2)/(8*np.pi)
        for cutoff, count in ((2e5, 280), (2e5, 1120), (2e6, 1120), (2e6, 4480)):
            sp.m.WMAX, sp.m.NW = cutoff, count
            free, vac = 0j, 0.0
            for (w,) in sp.m.nodi_w(0.0):
                free += np.trapezoid(sp.hbes(-(1+P+1j*w), -(1-P-1j*w), qff), w)/(4*np.pi**2)
                vac += np.trapezoid(np.arctan(w/0.5)/w, w)/(8*np.pi**2)
            s0 = sp.sr.chi_libero(P) if P <= 0.8 else free.real-np.log(2*cutoff)/(8*np.pi)
            error = vac-free.real+s0
            print(f"{P:.2f} {cutoff:.0e} {count:4d} {s0-exact_s0:+.9e} {error:+.9e} {-4*np.pi*error:+.9e}", flush=True)


if __name__ == "__main__":
    main()
