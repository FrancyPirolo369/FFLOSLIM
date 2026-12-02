#!/usr/bin/env python3
"""Righe di Sigma a forza bruta a k qualsiasi (28 ott): controllo del modello delle righe k > k_update_max (contatto
sul lato di buca + riga di bordo traslata sul lato w > 0) contro la Sigma vera dello stesso stato.
Stesse formule di sigma_eps_ir/brute_sigma.py (ne importa setup / t_of), ma:
  - Q fino al massimo della tabella (non solo dove A_pair pesa vicino a W = 0);
  - griglia nell'energia del partner e = W - w lineare fitta su tutto il campo che serve (w > 0: e in (-w, 0), buca del
    partner; w < 0: e in (0, -w), particella del partner) + geometrica vicino a 0;
  - w di entrambi i segni.
Ingressi: RUN/iter{IT}/density/proxy_pair_pinned.npz (coppia usata da Sigma) e RUN/iter{IT-1}/next_cubes (partner).
Confronto con le righe della cuba in uscita RUN/iter{IT}/next_cubes (mescolate: per le righe k > 8 = modello).
Uso (radice di SLIM): python3 test/integration_audit/sigma_rows_brute.py RUN IT SPIN K1:K2 W1:W2 [WORKERS]
Uscita: out/report_20261028/rows_brute/brute_<RUN>_<SPIN>_it<IT>.npz (si accumula fra chiamate)"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "test/integration_audit/sigma_eps_ir")
import numpy as np

import brute_sigma as bs

OUT = "out/report_20261028/rows_brute"


def job(args):
    q, eps = args
    return [bs.t_of(q, e) for e in eps]


def one_k(run, it, spin, k, targets, workers, pr, cube):
    qr, wr, ar = np.asarray(pr["q"]), np.asarray(pr["omega"]), np.asarray(pr["A_pair"])
    wpos = max([w for w in targets if w > 0] + [1.0])
    wneg = max([-w for w in targets if w < 0] + [1.0])
    eps = np.unique(np.concatenate((np.linspace(-1.15 * wpos, 1.15 * wneg, 701), -np.geomspace(1e-7, 0.05, 40),
                                    np.geomspace(1e-7, 0.05, 40), [0.0])))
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
    if os.environ.get("QWIN", "0") == "1":
        # riga a k grande: lato w > 0 coppie a Q ~ k +- kF_up (buca del mare, piu' code incoerenti), lato w < 0 coppie
        # occupate a Q piccolo: Q in [0, 2.5] U [k - 4, k + 4] (verificato contro la Q intera a k = 9.95)
        keep = (qn <= 2.5) | (np.abs(qn - k) <= 4.0)
        qn, qw, apq = qn[keep], qw[keep], apq[keep]
    with ProcessPoolExecutor(workers, initializer=bs.setup, initargs=(run, it, spin, k)) as ex:
        T = np.array(list(ex.map(job, [(q, eps) for q in qn], chunksize=4)))
    kc = np.asarray(cube["k"])
    ic = int(np.argmin(np.abs(kc - k)))
    out = []
    for wt in targets:
        lo, hi = (0.0, wt) if wt > 0 else (wt, 0.0)
        sg = 1.0 if wt > 0 else -1.0
        seg = np.unique(np.concatenate(([lo, hi], wr[(wr > lo) & (wr < hi)], np.linspace(lo, hi, 801))))
        ap_seg = np.array([np.interp(seg, wr, a) for a in apq])
        t_seg = np.array([np.interp(seg - wt, eps, t) for t in T])
        per_q = -(1 / (4 * np.pi)) * qn * qw * np.trapezoid(ap_seg * t_seg, seg, axis=1) * sg
        val = float(np.sum(per_q))
        cub = float(np.interp(wt, np.asarray(cube["w"][ic]), np.asarray(cube["ImS"][ic])))
        out.append((wt, val, cub))
        print(f"   k {k:6.3f} (riga cuba {kc[ic]:.3f}) w {wt:+8.2f}: forza bruta {val:+11.4e}   cuba {cub:+11.4e}", flush=True)
        if os.environ.get("QBANDS"):
            # 3 nov: da quali Q viene ImSigma (bordi in unita' di qff = sqrt(mu_up) - sqrt(mu_dn))
            qff = float(np.sqrt(float(cube["mu_up"])) - np.sqrt(float(cube["mu_dn"])))
            edges = [float(x) for x in os.environ["QBANDS"].split(":")]
            parts = [float(np.sum(per_q[(qn >= a * qff) & (qn < b * qff)])) for a, b in zip(edges[:-1], edges[1:])]
            print("        bande Q/qff " + "  ".join(f"[{a:g},{b:g}): {100 * p / val:5.1f}%" for (a, b), p
                                               in zip(zip(edges[:-1], edges[1:]), parts)), flush=True)
    return np.array(out), float(kc[ic])


def main():
    run, it, spin = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    ks = [float(x) for x in sys.argv[4].split(":")]
    targets = [float(x) for x in sys.argv[5].split(":")]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    pr = np.load(os.path.join("out/cluster", run, f"iter{it:03d}", "density", "proxy_pair_pinned.npz"))
    cube = np.load(glob.glob(os.path.join("out/cluster", run, f"iter{it:03d}", "next_cubes", f"A_komega_spin{spin}_iter*.npz"))[0])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"brute_{run}_{spin}_it{it}{os.environ.get('TAG', '')}.npz")
    store = dict(np.load(path, allow_pickle=True)) if os.path.exists(path) else {}
    for k in ks:
        res, kc = one_k(run, it, spin, k, targets, workers, pr, cube)
        store[f"k{kc:.4f}"] = res
        np.savez(path, **store)
    print(path)


if __name__ == "__main__":
    main()
