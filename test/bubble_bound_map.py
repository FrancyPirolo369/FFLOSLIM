#!/usr/bin/env python3
"""Dove la bolla supera il limite 2D |ImPi| <= 1/8 (2026-10-21): stesse celle del rivelatore BUBBLE-BOUND di run_test.py,
raggruppate per fasce di Q (in unita' di qff) e di Omega, con il peso 2 pi Q dQ dOmega dell'eccesso rispetto al totale.
Uso, da test/:  python3 bubble_bound_map.py ../out/P0p98_m93y [../out/P0p97_m153y ...]   (legge iter001, ITER=n per altre)"""
import os
import sys
import numpy as np

for run in sys.argv[1:]:
    t = np.load(os.path.join(run, f"iter{int(os.environ.get('ITER', 1)):03d}", "pairbuild", "pair", "pair_gamma_table.npz"))
    q, w = np.asarray(t["q"]).reshape(-1), np.asarray(t["omega"]).reshape(-1)
    im = np.asarray(t["ImPiNum"], dtype=float)
    wgt = np.asarray(t["residual_omega_taper_weight"], dtype=float) if "residual_omega_taper_weight" in t.files else 1.0
    q_guard = (float(t["residual_qmax_lambda"]) * float(t["p_int_max"])
               if "residual_qmax_lambda" in t.files and float(t["residual_qmax_lambda"]) > 0.0 else np.inf)
    qff = float(np.sqrt(float(t["mu_up"])) - np.sqrt(max(float(t["mu_dn"]), 0.0)))   # 2D: kF = sqrt(mu)
    region = (w[None, :] > 20.0) & (wgt > 0.05) & ((q > 1e-9) & (q < q_guard))[:, None]
    bad = region & (im < -0.125 * 1.05)
    meas = 2.0 * np.pi * np.abs(q)[:, None] * np.gradient(q)[:, None] * np.gradient(w)[None, :]
    excess = np.where(bad, -im - 0.125, 0.0)
    print(f"--- {run}: qff {qff:.4f}, guardia Q {q_guard:.2f}, {int(bad.sum())} celle su {int(bad.any(axis=1).sum())} righe; "
          f"eccesso pesato / |ImPi| pesato nella zona = {np.sum(excess * meas) / np.sum(np.abs(im) * meas * region):.2e}")
    if not bad.any():
        continue
    edges_q = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 20.0]
    edges_w = [20.0, 60.0, 120.0, 200.0, 300.0, np.inf]
    print("   Q/qff \\ Omega  " + "  ".join(f"{a:>4.0f}-{b:<4.0f}" for a, b in zip(edges_w[:-1], edges_w[1:])))
    for a, b in zip(edges_q[:-1], edges_q[1:]):
        rq = (q / qff >= a) & (q / qff < b)
        cells = []
        for c, d in zip(edges_w[:-1], edges_w[1:]):
            m = bad & rq[:, None] & ((w >= c) & (w < d))[None, :]
            cells.append(f"{int(m.sum()):3d}/{np.min(np.where(m, im, 0.0)):+.2f}" if m.any() else "    -    ")
        print(f"   {a:4.0f}-{b:<4.0f}        " + "  ".join(cells))
    # spilli (aliasing: il peso si sposta fra celle vicine) o eccesso vero? media di ImPi su finestre di Omega larghe WIN
    win = float(os.environ.get("WIN", 10.0))
    worst_avg, n_rows_avg = 0.0, 0
    for i in np.flatnonzero(bad.any(axis=1)):
        avg = np.array([np.trapezoid(im[i][(w >= c - win / 2) & (w <= c + win / 2)], w[(w >= c - win / 2) & (w <= c + win / 2)]) / win
                        for c in w[bad[i]]])
        worst_avg = min(worst_avg, float(avg.min()))
        n_rows_avg += int(np.any(avg < -0.125 * 1.05))
    print(f"   media su finestre di Omega larghe {win:g} centrate sulle celle cattive: peggiore {worst_avg:+.3f}, "
          f"righe con media oltre -1/8 (1+5%): {n_rows_avg}")
