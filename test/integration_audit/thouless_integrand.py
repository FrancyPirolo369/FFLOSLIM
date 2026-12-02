#!/usr/bin/env python3
"""Integrando della condizione di Thouless agli stati critici: ReGamma^-1(Q*, 0) = 1/g + int_0^Lambda dp I(p),
    I(p) = p phi(p) / (2 pi)^2,   phi(p) = 2 int_0^pi K(p, |Q* - p|) dphi,   K(k1, k2) = (1/pi) int_0^inf Re[G_up conj(G_dn)] dw
con le G della cuba sull'asse immaginario (stesse routine di test/static_gamma.py: niente griglia Omega, niente KK) e
con le G libere sulla stessa quadratura.  Q* = pin della tabella di quella iterazione (pair_q_selected).
Il libero e il vestito divergono entrambi come log Lambda; la differenza converge: se ne riporta anche la cumulata.

Uso (dalla radice di SLIM): python3 test/integration_audit/thouless_integrand.py RUN:IT_CUBE [RUN:IT_CUBE ...]
(IT_CUBE = iterazione delle cube d'ingresso; il pin e' letto dall'iterazione dopo).  Uscite in out/report_20261102/integrandi/.
"""
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "test"))
os.chdir(HERE)
import static_gamma as sg  # noqa: E402

OUT = "out/report_20261102/integrandi"
LAM = 12.0


def integrand(run, it):
    cd_ = f"out/cluster/{run}/iter{it:03d}/next_cubes"
    cu = sg.load_cube(glob.glob(f"{cd_}/A_komega_spinup*.npz")[0])
    cd = sg.load_cube(glob.glob(f"{cd_}/A_komega_spindown*.npz")[0])
    mu_up, mu_dn = cu["mu_up"], cu["mu_dn"]
    qff = np.sqrt(mu_up) - np.sqrt(mu_dn)
    pin = np.load(f"out/cluster/{run}/iter{it + 1:03d}/density/proxy_pair_pinned.npz")
    Q = float(pin["pair_q_selected"])
    w, wt = sg.omega_grid()
    sig = {}
    for name, cb in (("up", cu), ("dn", cd)):
        c, c1, _ = sg.sigma_const(cb["w"], cb["ReS"], cb["ImS"])
        sig[name] = (c, c1, sg.sigma_iw_rows(cb["w"], cb["ImS"], w))
    kfu, kfd = sg.dressed_kf(cu, mu_up), sg.dressed_kf(cd, mu_dn)
    kmax = LAM + max(2.0, 2.2 * qff) + 0.5
    kg = sg.fine_grid(cu["k"], list(kfu) + list(kfd) + [np.sqrt(mu_up), np.sqrt(mu_dn)], kmax, [LAM])
    iw = 1j * w[None, :]

    def g_at(cb, name, mu, kk):                     # come static_gamma.cmd_run, eta = 0
        c, c1, s_iw = sig[name]
        k = cb["k"]
        kk = np.asarray(kk, float)
        sre = np.array([np.interp(kk, k, s_iw[:, j].real) for j in range(w.size)]).T
        sim = np.array([np.interp(kk, k, s_iw[:, j].imag) for j in range(w.size)]).T
        cc = np.interp(kk, k, c) - cb["sigma0"]
        c1k = np.interp(kk, k, c1)
        return 1.0 / (iw - (kk[:, None] ** 2 - mu) - (cc[:, None] + c1k[:, None] * iw + sre + 1j * sim))

    gdn = g_at(cd, "dn", mu_dn, kg)
    g0d = 1.0 / (iw - (kg[:, None] ** 2 - mu_dn))
    br = sg.breaks_for(Q, list(kfu) + [np.sqrt(mu_up)], list(kfd) + [np.sqrt(mu_dn)])
    p, wp = sg.p_panels(br + [LAM], LAM)
    u = kg * kg
    phi = {"num": np.empty(p.size), "free": np.empty(p.size)}
    for i0 in range(0, p.size, 256):
        pp = p[i0:i0 + 256]
        Kn = sg.kernel(g_at(cu, "up", mu_up, pp), gdn, wt, w[-1])
        Kf = sg.kernel(1.0 / (iw - (pp[:, None] ** 2 - mu_up)), g0d, wt, w[-1])
        for j, pv in enumerate(pp):
            phi["num"][i0 + j] = sg.angular(Kn[j], u, pv, Q)
            phi["free"][i0 + j] = sg.angular(Kf[j], u, pv, Q)
    In = p * phi["num"] / (2 * np.pi) ** 2
    If = p * phi["free"] / (2 * np.pi) ** 2
    P = (mu_up - mu_dn) / (mu_up + mu_dn)
    return dict(run=run, it=it, P=P, Q=Q, qff=qff, kfu=np.sqrt(mu_up), kfd=np.sqrt(mu_dn), p=p, wp=wp, I_num=In, I_free=If,
                cum_diff=np.cumsum((In - If) * wp), sigma0_dn=cd["sigma0"])


def main():
    os.makedirs(OUT, exist_ok=True)
    for arg in sys.argv[1:]:
        run, it = arg.split(":")
        t0 = time.time()
        r = integrand(run, int(it))
        np.savez(f"{OUT}/integrando_{run}_it{int(it) + 1:03d}.npz", **r)
        np.savetxt(f"{OUT}/integrando_{run}_it{int(it) + 1:03d}.txt",
                   np.column_stack([r["p"], r["I_num"], r["I_free"], r["I_num"] - r["I_free"], r["cum_diff"]]),
                   header=(f"{run}, cube it{int(it):03d}, P = {r['P']:.4f}, Q* = {r['Q']:.6f} = {r['Q'] / r['qff']:.4f} Q_FF, "
                           f"kF_up = {r['kfu']:.6f}, kF_dn = {r['kfd']:.6f}, Lambda = {LAM:g}\n"
                           "ReGamma^-1(Q*, 0) = 1/g + int dp I(p); I = p phi(p)/(2 pi)^2, phi = angular integral of K(p, |Q* - p|)\n"
                           "colonne: p  I_vestito  I_libero  I_vestito-I_libero  cumulata di (I_vestito-I_libero)"))
        print(f"{run}: P {r['P']:.3f}, Q* {r['Q'] / r['qff']:.4f} qff, {r['p'].size} nodi p, "
              f"int(I_num - I_free) = {r['cum_diff'][-1]:+.6f}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
