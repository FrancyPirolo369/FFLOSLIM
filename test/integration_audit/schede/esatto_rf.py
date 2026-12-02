#!/usr/bin/env python3
"""g ESATTO delle run rf a d fissa (29 nov): static_gamma.py sulle cube finali -> max_Q ReGamma^-1(Q, 0) (colonna esatta eta = 0)
g = -4 pi (max + d) - ln2/2 (stessa formula del 25 nov, statico_dfixg_20261125), contro il g del ciclo (ultima it del loop.log) e
il g del candidato Matsubara alla stessa P e d.  Log di static_gamma in out/integration_audit/statico_rf_20261129/<TAG>.log.
Uso (da X_FFLO_SLIM):  FFLO_pristinee/.venv/bin/python3 test/integration_audit/schede/esatto_rf.py"""
import glob
import json
import math
import os
import re

R = "out/report_20261103/mini_sct/"
L = "out/integration_audit/statico_rf_20261129/"


def g_mats(P, sfx):
    t = open(f"{R}radice_P{P}{sfx}.esito").read()
    c = re.search(r"candidato (\S+)", t).group(1)
    l = [x for x in open(R + c + ".log") if "distanza" in x][-1]
    return float(l.split("g stato ")[1].split()[0])


def g_loop(d):
    s = None
    g = []
    for x in open(d + "/loop.log"):
        m = re.search(r"PAIR: .*shift=([-+\d.e]+)", x)
        if m:
            s = float(m.group(1))
        m = re.search(r"DISTANZA: d=([-+\d.e]+)", x)
        if m and s is not None:
            g.append(-4 * math.pi * (s + float(m.group(1))) - 0.5 * math.log(2))
    return g[-1]


print(f"{'run':13s} {'d':>9s}  {'Q*/qff':>6s}  {'g esatto':>9s}  {'g ciclo':>9s}  {'Matsubara':>9s}  {'esatto-M':>8s}  {'ciclo-esatto':>12s}")
for suf, sfx in (("gm150", "_gm150"), ("pkA", "")):
    for d in sorted(glob.glob(f"out/cluster/P0p*_{suf}")):
        t = os.path.basename(d)
        f = L + t + ".log"
        if not os.path.exists(f) or "ESATTA:" not in open(f).read():
            print(f"{t:13s} (static_gamma non finito)")
            continue
        righe = open(f).read().split("esatta(eta cube)")[-1].split("ESATTA:")[0].strip().splitlines()
        q, v = [], []
        for r in righe:
            p = r.split()
            if len(p) >= 3:
                q.append(float(p[0])); v.append(float(p[2]))
        i = max(range(len(v)), key=v.__getitem__)
        dd = json.load(open(d + "/config.json"))["delta"]
        ge = -4 * math.pi * (v[i] + dd) - 0.5 * math.log(2)
        P = "0." + t.split("_")[0][3:]
        gm, gl = g_mats(P, sfx), g_loop(d)
        print(f"{t:13s} {dd:9.3e}  {q[i]:6.3f}  {ge:+9.4f}  {gl:+9.4f}  {gm:+9.4f}  {ge - gm:+8.4f}  {gl - ge:+12.4f}")
