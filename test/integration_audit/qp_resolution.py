#!/usr/bin/env python3
"""Fermi liquid o no, e i picchi QP sono risolti?  Sulle cube d'ingresso di uno stato critico:
  (1) ImSigma(kF, w) a w piccolo e l'esponente locale d ln|ImS| / d ln|w|  (liquido di Fermi: 2; critico FFLO: ~2/3);
  (2) per righe k = kF (1 +- d): energia QP E_k (zero di w - (k^2 - mu) - (ReS - sigma0)), larghezza
      G_k = Z |ImS(k, E_k)| (Z dalla pendenza di ReS in E_k), e il passo dei nodi w della riga della cuba attorno a E_k.
Uso: python3 test/integration_audit/qp_resolution.py CUBEDIR [CUBEDIR ...]"""
import glob
import sys

import numpy as np

for cd in sys.argv[1:]:
    for spin in ("down", "up"):
        c = np.load(glob.glob(f"{cd}/A_komega_spin{spin}_*.npz")[0], allow_pickle=True)
        mu = float(np.ravel(c["mu_up" if spin == "up" else ("mu_dn" if "mu_dn" in c.files else "mu_down")])[0])
        k, W, RS, IS, s0 = np.asarray(c["k"]), np.asarray(c["w"]), np.asarray(c["ReS"]), np.asarray(c["ImS"]), float(c["sigma0"])
        kf = np.sqrt(mu)
        P = (float(np.ravel(c["mu_up"])[0]) - float(np.ravel(c["mu_dn" if "mu_dn" in c.files else "mu_down"])[0])) / 2
        j = int(np.argmin(np.abs(k - kf)))
        ws = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1])
        im = np.array([0.5 * (abs(np.interp(x, W[j], IS[j])) + abs(np.interp(-x, W[j], IS[j]))) for x in ws])
        ex = np.diff(np.log(im)) / np.diff(np.log(ws))
        print(f"== {cd.split('/')[2]} P={P:.2f} spin {spin}: kF={kf:.4f} (riga {k[j]:.5f}), sigma0={s0:+.3f}")
        print("   |ImS(kF,w)| w=" + " ".join(f"{x:g}:{v:.1e}" for x, v in zip(ws, im)))
        print("   esponente locale  " + " ".join(f"{e:+.2f}" for e in ex))
        for d in (-0.1, -0.03, -0.01, 0.01, 0.03, 0.1):
            i = int(np.argmin(np.abs(k - kf * (1 + d))))
            w, rs, ims = W[i], RS[i], IS[i]
            f = w - (k[i] ** 2 - mu) - (rs - s0)
            z = np.flatnonzero(np.diff(np.sign(f)) != 0)
            if not z.size:
                print(f"   k={k[i]:.4f} ({d:+.2f}): nessun polo"); continue
            z0 = z[np.argmin(np.abs(w[z]))]
            E = w[z0] - f[z0] * (w[z0 + 1] - w[z0]) / (f[z0 + 1] - f[z0])
            dre = np.gradient(rs, w)
            Z = 1.0 / (1.0 - np.interp(E, w, dre))
            G = Z * abs(np.interp(E, w, ims))
            sp = np.diff(w)[max(0, z0 - 1):z0 + 2]
            print(f"   k={k[i]:.4f} ({d:+.2f}): E_k={E:+.4e}  Z={Z:.3f}  larghezza={G:.2e}  passo w attorno al polo {sp.min():.1e}-{sp.max():.1e}  "
                  f"-> nodi per larghezza {G / max(sp.max(), 1e-300):.2f}")
