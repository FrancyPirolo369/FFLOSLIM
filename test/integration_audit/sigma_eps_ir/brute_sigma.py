#!/usr/bin/env python3
"""Riferimento a forza bruta per ImSigma_spin(k, w) su uno stato di produzione (26 ott; generalizza
out/report_20261022/sigma_bench/integrand_tangency.py a ogni stato, spin e riga).
ImSigma_s(k, w) = -(1/4 pi) int Q dQ int_{0..w} dW A_pair(Q, W) T(Q, W - w) sgn(w),  T(Q, e) = int_0^{2 pi} dth A_p(|Q - k|, e)
A_p = A del partner (l'altro spin) ricostruita da Sigma interpolata come nel motore (bilineare righe x w, verificata a 1e-14).
Angolo: griglia fittissima (uniforme + grappoli geometrici agli estremi dell'arco + grappoli adattati alla Lorentziana
dove l'arco attraversa il picco del partner), nessuna tabella dei picchi.  T su una griglia geometrica fine in e.  Q con
Gauss-Legendre per cella (16 punti sotto 1.5, 6 sopra), A_pair lineare fra le righe come nel motore, fin dove A_pair
a |W| < 0.05 pesa piu' di 1e-9 del massimo.
Ingressi: RUN/iter{IT}/density/proxy_pair_pinned.npz (coppia spostata, poli depositati) e RUN/iter{IT-1}/next_cubes.
Uso (dalla radice di SLIM): python3 test/integration_audit/sigma_eps_ir/brute_sigma.py RUN IT SPIN K W1:W2:.. [WORKERS]
Uscita: out/report_20261026/sigma_multi/brute_<RUN>_<spin>_k<K>.npz"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.density import load_seed

OUT = "out/report_20261026/sigma_multi"
_C = {}


def setup(run, it, spin, k):
    partner = "up" if spin == "down" else "down"
    c = load_seed(Path(glob.glob(os.path.join("out/cluster", run, f"iter{it - 1:03d}", "next_cubes",
                                              f"A_komega_spin{partner}_iter*.npz"))[0]))
    _C.update(kc=np.asarray(c["k"]), wc=np.asarray(c["w"]), res=np.asarray(c["res"]), ims=np.asarray(c["ims"]),
              s0=float(c["sigma0"]), mu=float(c["mu_up"] if partner == "up" else c["mu_dn"]),
              eta=float(os.environ.get("BRUTE_ETA", c["eta"])),
              k=float(k), cache={})


def rows_at(e):
    e = float(e)
    if e not in _C["cache"]:
        re = np.array([np.interp(e, w, r) for w, r in zip(_C["wc"], _C["res"])]) - _C["s0"]
        g = np.abs(np.array([np.interp(e, w, s) for w, s in zip(_C["wc"], _C["ims"])])) + _C["eta"]
        _C["cache"][e] = (re, g)
    return _C["cache"][e]


def f_pole(p, e):
    re, g = rows_at(e)
    return e - (p * p - _C["mu"]) - np.interp(p, _C["kc"], re), np.interp(p, _C["kc"], g)


def theta_grid(q, e, n_base=3000):
    k = _C["k"]
    th = np.concatenate((np.linspace(0, np.pi, n_base), np.geomspace(1e-10, 0.05, 300), np.pi - np.geomspace(1e-10, 0.05, 300)))
    th = np.unique(np.clip(th, 0, np.pi))
    p = np.sqrt(np.maximum(q * q + k * k - 2 * q * k * np.cos(th), 0.0))
    F, g = f_pole(p, e)
    extra = []
    for i in np.flatnonzero(np.sign(F[:-1]) * np.sign(F[1:]) < 0):
        t = F[i] / (F[i] - F[i + 1])
        tc = th[i] + t * (th[i + 1] - th[i])
        dF = abs((F[i + 1] - F[i]) / max(th[i + 1] - th[i], 1e-300))
        gt = max(0.5 * (g[i] + g[i + 1]) / max(dF, 1e-300), 1e-14)
        span = 4 * (np.pi / n_base) + 50 * gt
        u = np.linspace(-np.arctan(span / gt), np.arctan(span / gt), 801)
        extra.append(tc + gt * np.tan(u))
    if extra:
        th = np.unique(np.clip(np.concatenate([th] + extra), 0, np.pi))
    return th


def t_of(q, e):
    k = _C["k"]
    th = theta_grid(q, e)
    p = np.sqrt(np.maximum(q * q + k * k - 2 * q * k * np.cos(th), 0.0))
    F, g = f_pole(p, e)
    return 2.0 * np.trapezoid(g / np.pi / (F * F + g * g), th)


def job(args):
    q, eps = args
    return [t_of(q, e) for e in eps]


def main():
    run, it, spin, k, ws = sys.argv[1], int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), sys.argv[5]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    targets = [float(x) for x in ws.split(":")]
    pr = np.load(os.path.join("out/cluster", run, f"iter{it:03d}", "density", "proxy_pair_pinned.npz"))
    qr, wr, ar = np.asarray(pr["q"]), np.asarray(pr["omega"]), np.asarray(pr["A_pair"])
    near = np.array([np.trapezoid(np.abs(a[np.abs(wr) < 0.05]), wr[np.abs(wr) < 0.05]) for a in ar])
    qmax = float(qr[np.flatnonzero(near > 1e-9 * near.max())[-1]])
    wmax = max(abs(x) for x in targets)
    eps = np.unique(np.concatenate((-np.geomspace(1e-7, 1.15 * wmax, 50), [0.0], np.geomspace(1e-7, 1.15 * wmax, 50))))
    qn, qw, apq = [], [], []
    for j in range(qr.size - 1):
        lo, hi = qr[j], qr[j + 1]
        if lo >= qmax:
            break
        n = 16 if hi <= 1.5 else 6
        x, wg = np.polynomial.legendre.leggauss(n)
        qq = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        fr = (qq - lo) / (hi - lo)
        qn.append(qq); qw.append(0.5 * (hi - lo) * wg)
        apq.append((1 - fr)[:, None] * ar[j][None, :] + fr[:, None] * ar[j + 1][None, :])
    qn, qw, apq = np.concatenate(qn), np.concatenate(qw), np.concatenate(apq)
    print(f"{run} it{it} Sigma_{spin}(k = {k:.4f}): Q fino a {qmax:.2f} ({qn.size} nodi), e {eps.size} nodi, w {targets}", flush=True)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(run, it, spin, k)) as ex:
        T = np.array(list(ex.map(job, [(q, eps) for q in qn], chunksize=8)))
    tot = []
    for wt in targets:
        lo, hi = (0.0, wt) if wt > 0 else (wt, 0.0)
        sg = 1.0 if wt > 0 else -1.0
        seg = np.unique(np.concatenate(([lo, hi], wr[(wr > lo) & (wr < hi)], np.linspace(lo, hi, 201))))
        ap_seg = np.array([np.interp(seg, wr, a) for a in apq])
        t_seg = np.array([np.interp(seg - wt, eps, t) for t in T])
        per_q = -(1 / (4 * np.pi)) * qn * np.trapezoid(ap_seg * t_seg, seg, axis=1) * sg
        tot.append(float(np.sum(per_q * qw)))
        print(f"   w = {wt:+.5f}: ImSigma {tot[-1]:+.6e}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"brute_{run}_{spin}_k{k:.4f}.npz"), k=k, targets=np.array(targets),
                        total=np.array(tot), qstar=float(pr["pair_q_selected"]))


if __name__ == "__main__":
    main()
