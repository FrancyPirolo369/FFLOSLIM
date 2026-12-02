#!/usr/bin/env python3
"""Controllo delle run con --omega-dressed-step (28 ott): per ogni RUN
  - g (tabella), contact e Q del pin per iterazione dal loop.log;
  - sigma0_dn grezza (alpha_1) e mescolata delle iterazioni presenti in locale: punto fisso = grezza ~ ingresso;
  - forma del disco della tabella dell'ultima iterazione N contro la Thouless esatta (Matsubara, test/static_gamma.py)
    delle cube N-1 da cui e' nata, a Q/qff = 0, 0.1, 0.25, 0.5, 0.75, 1 (esatto: potenza libera dai tagli 16/20/24).
Criterio: disco entro ~1e-5 dall'esatto, |dg| < 0.002 e |dsigma0| < 0.3 per due iterazioni di fila.
Uso (radice di SLIM, dopo il pull): python3 test/integration_audit/morning_check.py RUN [RUN ...]
L'esatto (~2-3 min a run) va in out/report_20261028/exact/ e non viene rifatto se c'e' gia'."""
import glob
import os
import re
import subprocess
import sys

import numpy as np
from scipy.optimize import brentq

QF = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
EXD = "out/report_20261028/exact"


def exact_inf(path):
    e = np.load(path)
    L = [float(x) for x in e["lams"]]
    qe = np.asarray(e["q"] if "q" in e.files else e["Q"]).ravel()
    F = e["gamma0_inv"][:, None] + e["S_num"] - e["S_free"]
    i16, i20, i24 = (L.index(x) for x in (16.0, 20.0, 24.0))
    r = (F[0, i16] - F[0, i20]) / (F[0, i20] - F[0, i24])
    pw = brentq(lambda s: (16 ** -s - 20 ** -s) / (20 ** -s - 24 ** -s) - r, 0.2, 4.0)
    return qe, F[:, i24] - (F[:, i20] - F[:, i24]) / (20 ** -pw - 24 ** -pw) * 24 ** -pw


for run in sys.argv[1:]:
    d = os.path.join("out/cluster", run)
    log = open(os.path.join(d, "loop.log")).read()
    pair = {int(i): (float(c), float(s), float(q)) for i, c, s, q in
            re.findall(r"iter (\d+) PAIR: contact=([0-9.]+).*?shift=([-0-9.]+) Q=([-0-9.]+)", log)}
    print(f"\n===== {run}")
    print("  it    g tabella   contact   Q pin   sigma0_dn grezza / mescolata")
    for i in sorted(pair):
        c, s, q = pair[i]
        g = -4 * np.pi * s - np.log(2) / 2
        dr = os.path.join(d, f"iter{i:03d}", "density", "density_results.npz")
        sg = ""
        if os.path.exists(dr):
            z = np.load(dr, allow_pickle=True)
            sg = f"{float(z['alpha_1_sigma0_down']):+8.2f} / {float(z['alpha_0.4_sigma0_down']):+8.2f}"
        print(f"  {i:2d}   {g:.4f}    {c:.4f}   {q:.4f}   {sg}")
    tabs = sorted(glob.glob(os.path.join(d, "iter*/pairbuild/pair/pair_gamma_table.npz")))
    tabs = [t for t in tabs if glob.glob(os.path.join(d, f"iter{int(t.split('iter')[1][:3]) - 1:03d}/next_cubes/A_komega_spin*.npz"))]
    if not tabs:
        print("  nessuna tabella con le cube di ingresso in locale: niente confronto con l'esatto")
        continue
    t = tabs[-1]
    n = int(t.split("iter")[1][:3])
    os.makedirs(EXD, exist_ok=True)
    ex = os.path.join(EXD, f"exact_{run}_it{n - 1}.npz")
    if not os.path.exists(ex):
        cmd = [sys.executable, "test/static_gamma.py", "run", os.path.join(d, f"iter{n - 1:03d}", "next_cubes"),
               "--qfracs", ":".join(f"{x:g}" for x in QF), "--lams", "12:16:20:24", "--save", ex]
        with open(ex.replace(".npz", ".log"), "w") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    if not os.path.exists(ex):
        print(f"  esatto fallito, vedi {ex.replace('.npz', '.log')}")
        continue
    qe, inf = exact_inf(ex)
    T = np.load(t, allow_pickle=True)
    q, w = np.asarray(T["q"]).ravel(), np.asarray(T["omega"]).ravel()
    qff = np.sqrt(float(T["mu_up"])) - np.sqrt(float(T["mu_dn"]))
    re0 = np.interp(qe, q, np.asarray(T["ReInvGamma"])[:, int(np.argmin(np.abs(w)))])
    tab, exa = 1e5 * (re0 - re0[0]), 1e5 * (inf - inf[0])
    gt = -4 * np.pi * re0[qe <= qff * 1.0001].max() - np.log(2) / 2
    ge = -4 * np.pi * inf[qe <= qff * 1.0001].max() - np.log(2) / 2
    print(f"  disco tabella it{n} contro esatto delle cube it{n - 1}, ReG^-1(Q,0) - valore a Q=0 [1e-5]:")
    print("     Q/qff   " + " ".join(f"{x:7.2f}" for x in qe / qff))
    print("     tabella " + " ".join(f"{x:+7.2f}" for x in tab) + f"   g {gt:.4f}")
    print("     esatto  " + " ".join(f"{x:+7.2f}" for x in exa) + f"   g {ge:.4f}")
    print(f"     scarto massimo {np.max(np.abs(tab - exa)):.2f}e-5  ->  {'OK' if np.max(np.abs(tab - exa)) < 1.5 else 'DA GUARDARE'}")
