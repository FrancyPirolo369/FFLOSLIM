#!/usr/bin/env python3
"""La cupola a P diverse e' una sola curva? (4 nov 2026)  Bolla libera in unita' naturali x = Q/Q_FF, nu = w/E_*, con
E_* = Q_FF^2 kFup kFdn / P ~ h: la larghezza delle linee in unita' di Q_FF e'
  G(w) / Q_FF = [(w + Gamma_up)/(2 kFup) + (w + Gamma_dn)/(2 kFdn)] / Q_FF,  con w/(2kFup) + w/(2kFdn) = w Q_FF / E_*.
Per ogni P: Gamma misurata (riga kF della cuba) scalata da s; altezza e posizione del massimo di Pi(Q) - Pi(Q_FF).
Ascissa D = s [Gamma_up/(2 kFup) + Gamma_dn/(2 kFdn)] / Q_FF a nu = NU_REF.  Confronto con la formula MSCT (arXiv:2607.28335, Eq. 52).
Uso (radice di SLIM): python3 test/integration_audit/modello_collasso.py   ->  ring_cap/modello_collasso.npz + testo"""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from modello_potenze import OM, dalla_riga, pi_q

WORKERS = int(os.environ.get("WORKERS", "4"))
NU_REF = 0.01
RUNS = [(0.10, "out/cluster/P0p10_L6tT", 2), (0.20, "out/cluster/P0p20_L6tT", 4), (0.30, "out/cluster/P0p30_L6tT", 5), (0.40, "out/cluster/P0p40_L6tT", 5)]
SS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.5, 2.5, 4.0]
XS = np.array([1.0, 1.002, 1.005, 1.0075, 1.01, 1.015, 1.02, 1.025, 1.03, 1.035, 1.04, 1.05, 1.06, 1.08, 1.1, 1.15])


def main():
    out = {}
    zero = np.zeros_like(OM)
    with ProcessPoolExecutor(WORKERS) as pool:
        print(" P     Q_FF     E_*     wref     Gam_up   Gam_dn   D(s=1)   D_MSCT   D/D_MSCT")
        for P, run, it in RUNS:
            up = np.load(glob.glob(f"{run}/iter{it:03d}/next_cubes/A_komega_spinup_*.npz")[0], allow_pickle=True)
            dn = np.load(glob.glob(f"{run}/iter{it:03d}/next_cubes/A_komega_spindown_*.npz")[0], allow_pickle=True)
            mu, md = float(up["mu_up"]), float(up["mu_dn"])
            ku, kd = np.sqrt(mu), np.sqrt(md)
            qff = ku - kd
            es = qff * qff * ku * kd / P
            gu, _ = dalla_riga(up, ku)
            gd, _ = dalla_riga(dn, kd)
            wr = NU_REF * es
            gur, gdr = float(np.interp(wr, OM, gu)), float(np.interp(wr, OM, gd))
            d1 = (gur / (2 * ku) + gdr / (2 * kd)) / qff
            gam = (1 / (np.sqrt(3) * 2 ** (1 / 3))) * (2 * P) ** (4 / 3) / (ku * kd) * wr ** (2 / 3)      # Eq. 52, m = 1/2
            dm = (gam / (2 * ku) + gam / (2 * kd)) / qff
            print(f"{P:4.2f} {qff:8.5f} {es:8.4f} {wr:8.2e} {gur:8.2e} {gdr:8.2e} {d1:8.4f} {dm:8.4f} {d1 / dm:8.2f}", flush=True)
            hs, xt = [], []
            for s in SS:
                p = np.array(list(pool.map(pi_q, [(x * qff, s * gu, s * gd, zero, zero, mu, md) for x in XS])))
                r = 1e5 * (p - p[0])
                i = int(np.argmax(r))
                if 0 < i < XS.size - 1:   # parabola sui tre punti per non restare sulla griglia
                    a, b, c = r[i - 1:i + 2]
                    x0, x1, x2 = XS[i - 1:i + 2]
                    co = np.polyfit([x0, x1, x2], [a, b, c], 2)
                    xm = -co[1] / (2 * co[0])
                    h = np.polyval(co, xm)
                else:
                    xm, h = XS[i], r[i]
                hs.append(h); xt.append(xm)
            out[f"P{P:.2f}"] = np.array([np.array(SS) * d1, hs, xt]).T
            print("     s*D:  " + " ".join(f"{v:7.3f}" for v in np.array(SS) * d1))
            print("     h:    " + " ".join(f"{v:7.1f}" for v in hs))
            print("     Qtop: " + " ".join(f"{v:7.3f}" for v in xt), flush=True)
            out[f"D{P:.2f}"] = np.array([d1, dm])
    np.savez("out/report_20261103/ring_cap/modello_collasso.npz", **out)


if __name__ == "__main__":
    main()
