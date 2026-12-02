#!/usr/bin/env python3
"""Accuratezza e tempo di eb_vett.impi_v contro il riferimento adattivo fine (eb_proto) su 12 punti della 0.70 (cuba 17),
per alcune scelte dei parametri (23 nov 2026).  Uso (radice di SLIM): python3 test/energy_bubble/eb_vett_scan.py [--workers 6]"""
import argparse
import math
import multiprocessing as mp
import sys
import time

import numpy as np

sys.path.insert(0, "test/energy_bubble")
import eb_proto as E                                                # noqa: E402
import eb_vett as V                                                 # noqa: E402

RIF = "out/integration_audit/diagnosi_pair018_20261120/impi_qff_P0p70_dfixg_it018_fine.npz"
CUBA = "out/cluster/P0p70_dfixg/iter017/next_cubes/A_komega_spinup_iter017.npz"
VARIANTI = {
    "righe": dict(),                                   # dk_base 0.02, h_max 4 (default), righe di lunghezza variabile
    "righe_s10": dict(soglia_x=1e-10),
    "righe_s10_n3": dict(soglia_x=1e-10, n_eps=3),
}
_F = {}


def lavoro(t):
    nome, qv, w = t
    t0 = time.time()
    v = V.impi_v(qv, w, _F["up"], _F["dn"], lam=8.0, **VARIANTI[nome])
    return v, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--varianti", default=",".join(VARIANTI))
    a = ap.parse_args()
    b = np.load(RIF)
    qff = float(b["qff"])
    iq = [int(np.argmin(abs(b["q"] / qff - x))) for x in (1.0, 1.006, 1.027)]
    jw = [int(np.argmin(abs(b["omega"] - x))) for x in (-0.01, -0.001, 0.001, 0.01)]
    _F["up"], _F["dn"] = E.Field.from_cube(CUBA, "up"), E.Field.from_cube(CUBA.replace("spinup", "spindown"), "down")
    for nome in a.varianti.split(","):
        tasks = [(nome, float(b["q"][i]), float(b["omega"][j])) for i in iq for j in jw]
        with mp.get_context("fork").Pool(a.workers) as pool:
            res = pool.map(lavoro, tasks, chunksize=1)
        val = np.array([v for v, _ in res]).reshape(len(iq), len(jw))
        ref = np.array([[b["adattiva"][i, j] for j in jw] for i in iq])
        r = val / ref
        tp = np.array([t for _, t in res])
        print(f"{nome:14s} max|r-1| {np.max(np.abs(r - 1)):.2e}  mediana {np.median(np.abs(r - 1)):.2e}   tempo/punto "
              f"mediana {np.median(tp):.2f} s max {tp.max():.2f} s   " + " ".join(f"{x:.4f}" for x in r.ravel()), flush=True)
