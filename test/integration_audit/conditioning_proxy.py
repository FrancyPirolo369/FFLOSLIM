#!/usr/bin/env python3
"""Condizionamento del ritorno di coppia a bassa energia (28 ott, ipotesi di Codex): a stato fisso, quanto cambiano
contact, sigma0_dn grezza (pezzo w < 10) e canale del pin se si toccano le manopole della parte molle:
  delta 1e-7 / 1e-5 / 1e-4 (base 1e-6),  deposito dei poli spento,  disco ESATTO (ReGamma^-1(Q, Omega) corretto di
  [forma esatta - forma della tabella](Q) a ogni Omega; esatto = test/static_gamma.py sulle cube IT-1).
A_pair rifatta con le funzioni di produzione (apply_shift_to_pair_table + pair_pole_deposit), pin = massimo del disco
Q <= qff come in produzione; contact = pair_contact_from_shifted_table; ImSigma_dn(kF_dn, w) a forza bruta (formule di
sigma_eps_ir/brute_sigma.py, integrali angolari del partner una volta sola, nodi fitti al fondo della banda).
Uso (radice di SLIM): python3 test/integration_audit/conditioning_proxy.py RUN IT EXACT_NPZ [WORKERS]"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "test/integration_audit/sigma_eps_ir")
import numpy as np
from scipy.optimize import brentq

import brute_sigma as bs
from fflo.density import pair_contact_from_shifted_table, pair_pole_deposit
from fflo.pair_shifted import apply_shift_to_pair_table, load_pair_table

TARGETS = np.array([1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 1.8, 2.2, 3.0, 4.0, 6.0, 10.0])


def job(args):
    q, eps = args
    return [bs.t_of(q, e) for e in eps]


def exact_shape(path):
    e = np.load(path)
    L = [float(x) for x in e["lams"]]
    qe = np.asarray(e["q"] if "q" in e.files else e["Q"]).ravel()
    F = e["gamma0_inv"][:, None] + e["S_num"] - e["S_free"]
    i16, i20, i24 = (L.index(x) for x in (16.0, 20.0, 24.0))
    r = (F[0, i16] - F[0, i20]) / (F[0, i20] - F[0, i24])
    pw = brentq(lambda s: (16 ** -s - 20 ** -s) / (20 ** -s - 24 ** -s) - r, 0.2, 4.0)
    inf = F[:, i24] - (F[:, i20] - F[:, i24]) / (20 ** -pw - 24 ** -pw) * 24 ** -pw
    return qe, inf - inf[0]


def pinned(t, qff, delta, deposit):
    q, w = np.asarray(t["q"]), np.asarray(t["omega"])
    re0 = np.asarray(t["ReInvGamma"])[:, int(np.argmin(np.abs(w)))]
    m = q <= qff * (1 + 1e-9)
    qs = float(q[m][np.argmax(re0[m])])
    sh = apply_shift_to_pair_table(t, qs, subcritical_delta=delta, eta_floor_mode="exact_zero")
    n = 0
    if deposit:
        sh, n, _ = pair_pole_deposit(sh)
    A = np.asarray(sh["A_pair"], float)
    d2, C = pair_contact_from_shifted_table(q, w, A)
    return A, qs, n, C


def main():
    run, it, exact = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    d = os.path.join("out/cluster", run, f"iter{it:03d}")
    t0 = load_pair_table(os.path.join(d, "pairbuild/pair/pair_gamma_table.npz"))
    q, w = np.asarray(t0["q"]), np.asarray(t0["omega"])
    mu_up, mu_dn = float(t0["mu_up"]), float(t0["mu_dn"])
    qff = np.sqrt(mu_up) - np.sqrt(mu_dn)
    re = np.asarray(t0["ReInvGamma"])
    re0 = re[:, int(np.argmin(np.abs(w)))]
    qe, sh_ex = exact_shape(exact)
    sh_tab = np.interp(qe, q, re0) - np.interp(qe[0], q, re0)
    corr_e = sh_ex - sh_tab                                       # correzione di forma ai nodi dell'esatto
    corr = np.interp(q, qe, corr_e)                               # lineare in Q, costante oltre l'ultimo nodo (qff)
    t_ex = dict(t0)
    t_ex["ReInvGamma"] = re + corr[:, None]
    variants = [("base d1e-6", t0, 1e-6, True), ("d1e-7", t0, 1e-7, True), ("d1e-5", t0, 1e-5, True),
                ("d1e-4", t0, 1e-4, True), ("senza deposito", t0, 1e-6, False), ("disco esatto", t_ex, 1e-6, True)]
    A_var = {}
    for name, t, de, dep in variants:
        A_var[name] = pinned(t, qff, de, dep)
    cube = np.load(glob.glob(os.path.join("out/cluster", run, f"iter{it - 1:03d}", "next_cubes", "A_komega_spindown_iter*.npz"))[0])
    k = float(np.sqrt(float(cube["mu_dn"])))
    eps = np.unique(np.concatenate((-np.linspace(0, 1.15 * TARGETS.max(), 401), -np.linspace(0, mu_up + 4.0, 601),
                                    -np.geomspace(1e-7, 0.05, 60), [0.0])))
    qn, qw, frac, jlo = [], [], [], []
    for j in range(q.size - 1):
        lo, hi = q[j], q[j + 1]
        n = 16 if hi <= 1.5 else 6
        x, wg = np.polynomial.legendre.leggauss(n)
        qq = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        qn.append(qq); qw.append(0.5 * (hi - lo) * wg); frac.append((qq - lo) / (hi - lo)); jlo.append(np.full(n, j))
    qn, qw, frac, jlo = map(np.concatenate, (qn, qw, frac, jlo))
    with ProcessPoolExecutor(workers, initializer=bs.setup, initargs=(run, it, "down", k)) as ex:
        T = np.array(list(ex.map(job, [(qv, eps) for qv in qn], chunksize=4)))
    lw = np.log(TARGETS)
    P = (mu_up - mu_dn) / (mu_up + mu_dn)
    print(f"{run} it{it} (P {P:.2f}): correzione di forma esatto - tabella ai nodi Q/qff "
          + " ".join(f"{a:.2f}:{1e5 * b:+.2f}" for a, b in zip(qe / qff, corr_e)) + " [1e-5]")
    base = None
    for name, (A, qs, npole, C) in A_var.items():
        apq = (1 - frac)[:, None] * A[jlo] + frac[:, None] * A[jlo + 1]
        vals = []
        for wt in TARGETS:
            seg = np.unique(np.concatenate(([0.0, wt], w[(w > 0) & (w < wt)], np.linspace(0, wt, 801))))
            ap_seg = np.array([np.interp(seg, w, a) for a in apq])
            t_seg = np.array([np.interp(seg - wt, eps, tt) for tt in T])
            vals.append(float(np.sum(-(1 / (4 * np.pi)) * qn * qw * np.trapezoid(ap_seg * t_seg, seg, axis=1))))
        vals = np.array(vals)
        s0 = np.trapezoid(vals, lw) / np.pi
        if base is None:
            base = (vals, s0, C)
        print(f"   {name:15s}: pin Q/qff {qs / qff:.3f}, poli depositati {npole:3d}, contact {C:.4f} ({100 * (C / base[2] - 1):+6.2f}%), "
              f"sigma0 (w < 10) {s0:+8.3f} (Delta {s0 - base[1]:+.3f}),  ImSigma a w 0.01/0.3/1.8: "
              + " ".join(f"{100 * (v / b - 1):+6.1f}%" for v, b in zip(vals[[2, 5, 9]], base[0][[2, 5, 9]])))


if __name__ == "__main__":
    main()
