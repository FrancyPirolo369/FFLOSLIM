#!/usr/bin/env python3
"""Storia per iterazione, pipeline in frequenze reali: g, pin, massimo locale oltre dkF (Q*/dkF - 1 in %, cupola 1e-5, stesso
trovamassimo di qstar.py) e massimo globale (Q/dkF, quanto sta sopra il valore a dkF).  Dati: iterNNN/density/proxy_pair_pinned.npz.
Uso (radice di SLIM): python3 test/integration_audit/schede/qstar_storia.py [N ultime iterazioni, default 8]"""
import glob, re, sys
import numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 8
RUNS = [(0.10, "P0p10_d1e6x"), (0.10, "P0p10_L6tT"), (0.20, "P0p20_d1e6x"), (0.20, "P0p20_L6tT"), (0.30, "P0p30_L6tT"), (0.40, "P0p40_L6tT"),
        (0.50, "P0p50_v30L"), (0.60, "P0p60_d6m"), (0.65, "P0p65_v30L"), (0.70, "P0p70_v30L"), (0.75, "P0p75_v30L"), (0.80, "P0p80_v30L"),
        (0.85, "P0p85_cvugtO"), (0.90, "P0p90_hp10drgtO"), (0.95, "P0p95_hp10drsgt"), (0.97, "P0p97_m67ysgtLO")]


def massimo(x, y):
    """come qstar.py: massimo locale per Q > Q_FF rispetto a Q_FF, parabola sul 15% alto della cupola"""
    o = np.argsort(x)
    u, i = np.unique(np.asarray(x)[o], return_index=True)
    v = np.asarray(y)[o][i]
    k = np.flatnonzero((u >= 1.0) & (u < 1.3))
    j = k[int(np.argmax(v[k]))]
    if j == k[0] or v[j] - np.interp(1.0, u, v) < 1e-3:
        return 1.0, 0.0
    c = v[j] - np.interp(1.0, u, v)
    s = np.flatnonzero((v > v[j] - 0.15 * c) & (np.abs(u - u[j]) < 0.05))
    if s.size >= 5:
        a = np.polyfit(u[s], v[s], 2)
        if a[0] < 0:
            return float(-a[1] / (2 * a[0])), float(c)
    return float(u[j]), float(c)


def g_iter(run):
    g = {}
    try:
        for l in open(f"out/cluster/{run}/loop.log", errors="ignore"):
            m = re.search(r"iter (\d+) PAIR: .*shift=([-+\d.eE]+)", l)
            if m:
                g[int(m.group(1))] = -4 * np.pi * float(m.group(2)) - 0.5 * np.log(2)
    except OSError:
        pass
    return g


for P, run in RUNS:
    fs = sorted(glob.glob(f"out/cluster/{run}/iter*/density/proxy_pair_pinned.npz"))[-N:]
    if not fs:
        continue
    qff = np.sqrt(1 + P) - np.sqrt(1 - P)
    G = g_iter(run)
    rows = []
    for f in fs:
        it = int(re.search(r"iter(\d+)", f).group(1))
        z = np.load(f, allow_pickle=True)
        q = z["q"] / qff
        y = -1e5 * z["RePi"][:, int(np.argmin(np.abs(z["omega"])))]
        x, c = massimo(q, y)
        m = (q > 1e-9) & (q <= 2)
        ig = np.flatnonzero(m)[np.argmax(y[m])]
        rows.append((it, G.get(it, np.nan), float(z["pair_q_selected"]) / qff, 100 * (x - 1), c, q[ig], y[ig] - np.interp(1.0, q, y)))
    print(f"P {P:.2f} {run[6:]}")
    print("   it      " + " ".join(f"{r[0]:7d}" for r in rows))
    print("   g       " + " ".join(f"{r[1]:+7.4f}" for r in rows))
    print("   pin/dkF " + " ".join(f"{r[2]:7.4f}" for r in rows))
    print("   Q*-1 %  " + " ".join(f"{r[3]:7.2f}" for r in rows))
    print("   cupola  " + " ".join(f"{r[4]:7.2f}" for r in rows))
    print("   maxglob " + " ".join(f"{r[5]:7.4f}" for r in rows))
    print("   sopra   " + " ".join(f"{r[6]:7.2f}" for r in rows))
