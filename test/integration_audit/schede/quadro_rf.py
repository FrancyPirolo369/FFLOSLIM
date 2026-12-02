#!/usr/bin/env python3
"""Quadro delle run in frequenze reali a d fissa (launch_d_fisso.sh) contro il candidato Matsubara alla stessa P (27 nov).
Per ogni out/cluster/P0p*_<SUF>/loop.log: iterazioni fatte, g del ciclo = -4 pi (shift + d) - ln2/2 alle ultime it, passo,
rapporto fra passi e limite geometrico stimato, contact, Q del pin, minuti/it, stato; bersaglio = g dello stato Matsubara
candidato della radice (radice_P<P>[_gm150].esito -> <candidato>.log "g stato").
Il g del ciclo sta sotto lo statico esatto delle stesse cube di 0.0025-0.0056 a G = 0.0952 (offset UV, 25-26 nov): il confronto
vero si fa con static_gamma sulle cube finali.
Uso (da X_FFLO_SLIM):  FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/quadro_rf.py pkA:  gm150:_gm150"""
import glob
import math
import os
import re
import sys

R = "out/report_20261103/mini_sct/"
SERIE = sys.argv[1:] or ["pkA:", "gm150:_gm150"]          # SUF delle run rf : suffisso dei registri della radice Matsubara


def g_mats(P, sfx):
    f = f"{R}radice_P{P}{sfx}.esito"
    if not os.path.exists(f):
        return None, "-"
    t = open(f).read()
    c = re.search(r"candidato (\S+)", t).group(1)
    l = [x for x in open(R + c + ".log") if "distanza" in x][-1]
    return float(l.split("g stato ")[1].split()[0]), t.strip().splitlines()[-1].split()[0]


for voce in SERIE:
    suf, sfx = voce.split(":")
    for d in sorted(glob.glob(f"out/cluster/P0p*_{suf}")):
        P = "0." + os.path.basename(d).split("_")[0][3:]
        gm, ver = g_mats(P, sfx)
        print(f"== {os.path.basename(d)}   Matsubara g {gm if gm is None else f'{gm:+.5f}'} ({ver})")
        if not os.path.exists(d + "/loop.log"):
            print("   niente loop.log")
            continue
        it, g, c, q, tm, s = {}, {}, {}, {}, {}, None
        for x in open(d + "/loop.log"):
            m = re.search(r"iter (\d+) PAIR: contact=([\d.]+) .*shift=([-+\d.e]+) Q=([\d.]+)", x)
            if m:
                i = int(m.group(1)); c[i] = float(m.group(2)); s = float(m.group(3))
            m = re.search(r"iter (\d+) DISTANZA: d=([-+\d.e]+) .*Q/qff=([\d.]+)", x)
            if m and s is not None:
                i = int(m.group(1)); g[i] = -4 * math.pi * (s + float(m.group(2))) - 0.5 * math.log(2); q[i] = float(m.group(3))
            m = re.search(r"iter (\d+) TIME: ([\d.]+) min", x)
            if m:
                tm[int(m.group(1))] = float(m.group(2))
        ii = sorted(g)
        for i in ii[-4:]:
            dg = g[i] - g[i - 1] if i - 1 in g else float("nan")
            print(f"   it {i:3d}  g {g[i]:+.5f}  passo {dg:+.5f}  contact {c.get(i, float('nan')):.5f}  Q/qff {q[i]:.4f}  "
                  f"{tm.get(i, float('nan')):5.1f} min" + (f"   g - Mats {g[i] - gm:+.4f}" if gm is not None else ""))
        if len(ii) >= 3:
            a, b, e = (g[k] for k in ii[-3:])
            r = (e - b) / (b - a) if b != a else float("nan")
            lim = e + (e - b) * r / (1 - r) if 0 < r < 0.95 else float("nan")
            print(f"   rapporto fra passi {r:.2f}  limite geometrico {lim:+.5f}" + (f"  (- Mats {lim - gm:+.4f})" if gm is not None and lim == lim else ""))
        stato = "CONVERGED" if os.path.exists(d + "/CONVERGED") else "SOPRACRITICO" if os.path.exists(d + "/SOPRACRITICO") else ""
        coda = open(d + "/loop.log").read().strip().splitlines()[-1][:110]
        print(f"   {stato or 'ultima riga: ' + coda}")
