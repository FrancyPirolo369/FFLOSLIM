#!/usr/bin/env python3
"""ImPi(Q, Omega) della tabella di produzione (iter018 di una run dfixg, costruita dalla cuba dell'iterazione prima) contro
la ImPi adattiva indipendente test/energy_bubble/eb_proto.impi sulla STESSA cuba (20 nov 2026).
Vicino a Q_FF e a |Omega| piccole: e' la regione che decide il peso delle fluttuazioni critiche (smorzamento a kF).
Uso (radice di SLIM):
  python3 test/integration_audit/impi_qff_rf018.py RUN_DIR IT_TABELLA [--workers 6] [--fine]
  es. out/cluster/P0p70_dfixg 18  -> tabella iter018/pairbuild/pair, cuba iter017/next_cubes
Uscita: stdout e out/integration_audit/diagnosi_pair018_20261120/impi_qff_<run>_it<IT>.npz"""
import argparse
import glob
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path[:0] = ["test/energy_bubble", "test", "."]
import eb_proto as E                                                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("it", type=int)
ap.add_argument("--workers", type=int, default=6)
ap.add_argument("--fine", action="store_true", help="quadrature x1.5-2 (controllo di convergenza)")
ap.add_argument("--qfr", default="0:0.9:0.97:0.993:1:1.0006:1.003:1.006:1.03:1.1", help="Q/qff separati da ':' (riga di tabella piu' vicina)")
ap.add_argument("--om", default="-0.1:-0.03:-0.01:-0.003:-0.001:0.001:0.003:0.01:0.03:0.1", help="Omega separati da ':'")
a = ap.parse_args()
t = np.load(f"{a.run}/iter{a.it:03d}/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
up = glob.glob(f"{a.run}/iter{a.it - 1:03d}/next_cubes/A_komega_spinup_*.npz")[0]
dn = up.replace("spinup", "spindown")
mu_up, mu_dn = float(t["mu_up"]), float(t["mu_dn"])
qff = np.sqrt(mu_up) - np.sqrt(mu_dn)
q, w = t["q"], t["omega"]
iqs = sorted({int(np.argmin(abs(q / qff - float(x)))) for x in a.qfr.split(":")})
oms = np.array([float(x) for x in a.om.split(":")])
F = {}
KW = dict(n_pk=24, n_reg=9, n_th_reg=9, n_eps=8) if a.fine else dict(n_pk=16, n_reg=6, n_th_reg=6, n_eps=4)


def punto(task):
    iq, j = task
    return E.impi(float(q[iq]), float(w[j]), F["up"], F["dn"], lam=8.0, **KW)


if __name__ == "__main__":
    F["up"], F["dn"] = E.Field.from_cube(up, "up"), E.Field.from_cube(dn, "down")
    js = [int(np.argmin(abs(w - o))) for o in oms]
    tasks = [(iq, j) for iq in iqs for j in js]
    with mp.get_context("fork").Pool(a.workers) as pool:
        val = np.array(pool.map(punto, tasks, chunksize=1)).reshape(len(iqs), len(js))
    tab = np.array([[t["ImPiNum"][iq, j] for j in js] for iq in iqs])
    print(f"cuba {os.path.basename(up)}  tabella iter{a.it:03d}  quadrature {'fini' if a.fine else 'standard'}  (eta cuba {F['up'].eta:g})")
    print("ImPi: tabella / adattiva  (rapporto)")
    print("Q/qff    " + "".join(f"{w[j]:>+22.4f}" for j in js))
    for i, iq in enumerate(iqs):
        print(f"{q[iq] / qff:.5f} " + "".join(f"  {tab[i, k]:+.3e}/{val[i, k]:+.3e}" for k in range(len(js))))
        print(" " * 9 + "".join(f"{'(' + format(tab[i, k] / val[i, k], '.3f') + ')':>22s}" for k in range(len(js))))
    os.makedirs("out/integration_audit/diagnosi_pair018_20261120", exist_ok=True)
    sub = "" if a.qfr == ap.get_default("qfr") and a.om == ap.get_default("om") else f"_{len(iqs)}x{len(js)}"
    f = f"out/integration_audit/diagnosi_pair018_20261120/impi_qff_{os.path.basename(a.run.rstrip('/'))}_it{a.it:03d}{'_fine' if a.fine else ''}{sub}.npz"
    np.savez(f, q=q[iqs], omega=w[js], tabella=tab, adattiva=val, qff=qff)
    print("salvato", f)
