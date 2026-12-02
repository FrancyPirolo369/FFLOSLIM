#!/usr/bin/env python3
"""Perche' il motore di Sigma sta 4-8% sotto la forza bruta a w grandi (28 ott, prova a costo basso).
ImSigma_dn(kF_dn, w) = -(1/4 pi) int Q dQ int_0^w dW A_pair(Q, W) T(Q, W - w), T = integrale angolare del partner
(sigma_eps_ir/brute_sigma.py, calcolato una volta sola).  Tre integrazioni della stessa T e della stessa A_pair:
  piena   : W su nodi della tabella + 801 punti lineari (forza bruta di riferimento);
  nodi    : W solo sui nodi della tabella dentro (0, w) (+ estremi): quadratura grossa nella finestra (w - mu_up, w);
  mare    : piena ma senza il partner sotto il fondo del mare (e < -mu_up: code incoerenti del maggioritario).
Confronto col motore: iter{IT}/density/imsigma_down_checkpoint.npz.
Uso (radice di SLIM): python3 test/integration_audit/engine_deficit_proxy.py RUN IT [WORKERS]"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "test/integration_audit/sigma_eps_ir")
import numpy as np

import brute_sigma as bs

TARGETS = [1.0, 3.0, 10.0, 50.0, 100.0, 150.0, 200.0, 300.0, 390.0]


def job(args):
    q, eps = args
    return [bs.t_of(q, e) for e in eps]


def main():
    run, it = sys.argv[1], int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    d = os.path.join("out/cluster", run, f"iter{it:03d}")
    pr = np.load(os.path.join(d, "density/proxy_pair_pinned.npz"))
    qr, wr, ar = np.asarray(pr["q"]), np.asarray(pr["omega"]), np.asarray(pr["A_pair"])
    ck = np.load(os.path.join(d, "density/imsigma_down_checkpoint.npz"))
    cube = np.load(glob.glob(os.path.join("out/cluster", run, f"iter{it - 1:03d}", "next_cubes", "A_komega_spindown_iter*.npz"))[0])
    mu_up, mu_dn = float(cube["mu_up"]), float(cube["mu_dn"])
    kc = np.asarray(ck["k_sparse"])
    ik = int(np.argmin(np.abs(kc - np.sqrt(mu_dn))))
    k = float(kc[ik])
    # fondo della banda del maggioritario (e ~ -mu_up) e livello di Fermi: nodi fitti (con passo ~1 la forza bruta sbaglia)
    eps = np.unique(np.concatenate((-np.linspace(0, 1.15 * max(TARGETS), 461), -np.linspace(0, mu_up + 4.0, 801),
                                    -np.geomspace(1e-7, 0.05, 60), [0.0])))
    qn, qw, apq = [], [], []
    for j in range(qr.size - 1):
        lo, hi = qr[j], qr[j + 1]
        n = 16 if hi <= 1.5 else 6
        x, wg = np.polynomial.legendre.leggauss(n)
        qq = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        fr = (qq - lo) / (hi - lo)
        qn.append(qq); qw.append(0.5 * (hi - lo) * wg)
        apq.append((1 - fr)[:, None] * ar[j][None, :] + fr[:, None] * ar[j + 1][None, :])
    qn, qw, apq = np.concatenate(qn), np.concatenate(qw), np.concatenate(apq)
    with ProcessPoolExecutor(workers, initializer=bs.setup, initargs=(run, it, "down", k)) as ex:
        T = np.array(list(ex.map(job, [(q, eps) for q in qn], chunksize=4)))
    eng_w, eng = np.asarray(ck["omega"]), np.asarray(ck["im_sparse"])[ik]
    print(f"{run} it{it}, k = {k:.4f}: ImSigma_dn [piena = forza bruta | nodi della tabella | senza e < -mu_up | motore]")
    for wt in TARGETS:
        out = []
        for mode in ("piena", "nodi", "mare"):
            inside = wr[(wr > 0) & (wr < wt)]
            seg = np.unique(np.concatenate(([0.0, wt], inside))) if mode == "nodi" else \
                np.unique(np.concatenate(([0.0, wt], inside, np.linspace(0, wt, 801))))
            ap_seg = np.array([np.interp(seg, wr, a) for a in apq])
            e_seg = seg - wt
            t_seg = np.array([np.interp(e_seg, eps, t) for t in T])
            if mode == "mare":
                t_seg = np.where(e_seg[None, :] < -mu_up, 0.0, t_seg)
            out.append(float(np.sum(-(1 / (4 * np.pi)) * qn * qw * np.trapezoid(ap_seg * t_seg, seg, axis=1))))
        # pezzo e < -mu_up diviso per impulso del partner (~Q, k piccolo) e profondita'
        seg = np.unique(np.concatenate(([0.0, wt], wr[(wr > 0) & (wr < wt)], np.linspace(0, wt, 801))))
        ap_seg = np.array([np.interp(seg, wr, a) for a in apq])
        e_seg = seg - wt
        t_seg = np.array([np.interp(e_seg, eps, t) for t in T])
        cell = -(1 / (4 * np.pi)) * (qn * qw)[:, None] * ap_seg * t_seg
        tw = np.zeros(seg.size); tw[:-1] += 0.5 * np.diff(seg); tw[1:] += 0.5 * np.diff(seg)
        cell = cell * tw[None, :]
        below = e_seg < -mu_up
        shallow = below & (e_seg > -mu_up - 3.0)
        parts = [cell[np.ix_(qn <= 12, shallow)].sum(), cell[np.ix_(qn <= 12, below & ~shallow)].sum(),
                 cell[np.ix_(qn > 12, below)].sum()]
        n_in = int(((wr > max(wt - mu_up, 0)) & (wr < wt)).sum())
        e = float(np.interp(wt, eng_w, eng))
        print(f"   w {wt:6.1f}: {out[0]:+9.4f} | {out[1]:+9.4f} ({100 * (out[1] / out[0] - 1):+5.1f}%) | {out[2]:+9.4f} "
              f"({100 * (out[2] / out[0] - 1):+5.1f}%) | {e:+9.4f} ({100 * (e / out[0] - 1):+5.1f}%)   e < -mu_up: Q<=12 appena sotto il fondo "
              f"{parts[0]:+.4f}, Q<=12 profondo {parts[1]:+.4f}, Q>12 {parts[2]:+.4f}")


if __name__ == "__main__":
    main()
