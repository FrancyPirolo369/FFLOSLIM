#!/usr/bin/env python3
"""Quanto pesa il rumore di Gamma^-1 vicino a Omega = 0 sulle righe del disco (28 ott, prova a costo basso).

Il peso di coppia usato da Sigma viene rifatto dalla tabella con le funzioni di produzione (apply_shift_to_pair_table
con delta 1e-6 ed eta_floor exact_zero, poi pair_pole_deposit): controllo = proxy_pair_pinned salvato.  Poi ImGamma^-1 o
ReGamma^-1 vengono perturbati sulle righe Q < QMAX per |Omega| < OM al livello del rumore misurato (1e-5), e
ImSigma_dn(kF_dn, w) viene ricalcolata a forza bruta (stesse formule di sigma_eps_ir/brute_sigma.py) per w fino a 10.
Le integrali angolari del partner T(Q, e) non dipendono da A_pair: calcolate una volta sola.
Varianti:  Im+ |ImG^-1| + EPS,  Im- |ImG^-1| - EPS (segno conservato),  ImR rumore liscio casuale +-EPS su ImG^-1
(segno conservato),  ReR rumore liscio casuale +-EPS su ReG^-1 (il pin viene ricalcolato come in produzione).
Delta sigma0 = (1/pi) int Delta ImSigma / w dw sui punti calcolati (trapezio in ln w; oltre w = 10 nessun cambio).
Uso (radice di SLIM): python3 test/integration_audit/noise_proxy.py RUN IT [EPS=1e-5] [OM=2] [QMAX=1.6] [WORKERS=10]"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "test/integration_audit/sigma_eps_ir")
import numpy as np

import brute_sigma as bs
from fflo.density import pair_pole_deposit
from fflo.pair_shifted import apply_shift_to_pair_table, load_pair_table

run, it = sys.argv[1], int(sys.argv[2])
EPS = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-5
OM = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
QMAX = float(sys.argv[5]) if len(sys.argv) > 5 else 1.6
WORKERS = int(sys.argv[6]) if len(sys.argv) > 6 else 10
TARGETS = np.array([1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0, 1.5, 1.8, 2.2, 3.0, 4.0, 6.0, 10.0])


def job(args):
    q, eps = args
    return [bs.t_of(q, e) for e in eps]


def smooth_noise(q, w, m, seed):
    """Rumore liscio in (Q, Omega): somma di 6 coseni casuali, ampiezza massima 1 dentro la maschera."""
    rng = np.random.default_rng(seed)
    Q, W = np.meshgrid(q, w, indexing="ij")
    f = np.zeros_like(Q)
    for _ in range(6):
        f += np.cos(rng.uniform(1, 8) * Q + rng.uniform(0, 2 * np.pi)) * np.cos(rng.uniform(1, 12) / OM * W + rng.uniform(0, 2 * np.pi))
    f /= np.abs(f[m]).max()
    return np.where(m, f, 0.0)


def pinned(table, qs):
    sh = apply_shift_to_pair_table(table, qs, subcritical_delta=1e-6, eta_floor_mode="exact_zero")
    sh, n, wt = pair_pole_deposit(sh)
    return np.asarray(sh["A_pair"], float), n


def main():
    d = os.path.join("out/cluster", run, f"iter{it:03d}")
    t0 = load_pair_table(os.path.join(d, "pairbuild/pair/pair_gamma_table.npz"))
    pp = np.load(os.path.join(d, "density/proxy_pair_pinned.npz"))
    qs = float(pp["pair_q_selected"])
    q, w = np.asarray(t0["q"]), np.asarray(t0["omega"])
    A0, n0 = pinned(t0, qs)
    ctrl = np.max(np.abs(A0 - np.asarray(pp["A_pair"]))) / np.max(np.abs(pp["A_pair"]))
    print(f"controllo: A_pair rifatta vs salvata, scarto massimo relativo {ctrl:.1e} ({n0} poli depositati)", flush=True)
    m = (q[:, None] < QMAX) & (np.abs(w[None, :]) < OM)
    im, re = np.asarray(t0["ImInvGamma"]), np.asarray(t0["ReInvGamma"])
    sgn = np.sign(im)
    var = {"base": A0}
    for name, new_im, new_re in (
            ("Im+", np.where(m, im + EPS * np.where(sgn == 0, np.sign(w)[None, :], sgn), im), re),
            ("Im-", np.where(m, sgn * np.maximum(np.abs(im) - EPS, 0.0), im), re),
            ("ImR", np.where(m, sgn * np.maximum(np.abs(im) + EPS * smooth_noise(q, w, m, 1), 0.0), im), re),
            ("ReR", im, re + EPS * smooth_noise(q, w, m, 2))):
        t = dict(t0)
        t["ImInvGamma"], t["ReInvGamma"] = new_im, new_re
        var[name], n = pinned(t, qs)
        dA = var[name] - A0
        win = m & (np.abs(dA) > 0)
        print(f"  {name}: poli depositati {n}, |Delta A_pair| max {np.abs(dA).max():.3g}, "
              f"peso Q dQ dW cambiato nella finestra {np.sum(np.trapezoid(np.abs(dA) * m, w, axis=1) * q) * np.gradient(q).mean():.3g}", flush=True)
    cube = np.load(glob.glob(os.path.join("out/cluster", run, f"iter{it - 1:03d}", "next_cubes", "A_komega_spindown_iter*.npz"))[0])
    k = float(np.sqrt(float(cube["mu_dn"])))
    eps = np.unique(np.concatenate((-np.linspace(0, 1.15 * TARGETS.max(), 401), -np.geomspace(1e-7, 0.05, 60), [0.0])))
    qn, qw, frac, jlo = [], [], [], []
    for j in range(q.size - 1):
        lo, hi = q[j], q[j + 1]
        n = 16 if hi <= 1.5 else 6
        x, wg = np.polynomial.legendre.leggauss(n)
        qq = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        qn.append(qq); qw.append(0.5 * (hi - lo) * wg); frac.append((qq - lo) / (hi - lo)); jlo.append(np.full(n, j))
    qn, qw, frac, jlo = map(np.concatenate, (qn, qw, frac, jlo))
    print(f"Sigma_dn(k = {k:.4f}): {qn.size} nodi Q, {eps.size} nodi e, w fino a {TARGETS.max():g}", flush=True)
    with ProcessPoolExecutor(WORKERS, initializer=bs.setup, initargs=(run, it, "down", k)) as ex:
        T = np.array(list(ex.map(job, [(qv, eps) for qv in qn], chunksize=4)))
    res = {}
    for name, A in var.items():
        apq = (1 - frac)[:, None] * A[jlo] + frac[:, None] * A[jlo + 1]
        vals = []
        for wt in TARGETS:
            seg = np.unique(np.concatenate(([0.0, wt], w[(w > 0) & (w < wt)], np.linspace(0, wt, 801))))
            ap_seg = np.array([np.interp(seg, w, a) for a in apq])
            t_seg = np.array([np.interp(seg - wt, eps, tt) for tt in T])
            vals.append(float(np.sum(-(1 / (4 * np.pi)) * qn * qw * np.trapezoid(ap_seg * t_seg, seg, axis=1))))
        res[name] = np.array(vals)
    b = res["base"]
    print("\n   w      " + " ".join(f"{x:9.3g}" for x in TARGETS))
    print("   base   " + " ".join(f"{x:+9.3f}" for x in b))
    lw = np.log(TARGETS)
    for name in ("Im+", "Im-", "ImR", "ReR"):
        r = res[name]
        ds0 = np.trapezoid(r - b, lw) / np.pi
        print(f"   {name:6s} " + " ".join(f"{100 * (x - y) / abs(y):+8.2f}%" for x, y in zip(r, b)) + f"   Delta sigma0 ~ {ds0:+.3f}")
    print(f"   (sigma0 base dal pezzo w < 10: {np.trapezoid(b, lw) / np.pi:+.2f})")
    np.savez(f"out/report_20261028/noise_proxy_{run}_it{it}.npz", targets=TARGETS, **{k_: v for k_, v in res.items()})


if __name__ == "__main__":
    main()
