#!/usr/bin/env python3
"""Posizione del massimo di Re Gamma^-1(Q, 0) e cupola oltre Delta kF = kF_up - kF_dn, tutte le P, due pipeline.
Pipeline: ultima iterazione in locale con density/proxy_pair_pinned.npz (Re Gamma^-1 = cost - RePi a omega = 0, pair_q_selected = pin).
Matsubara: stati M<P><suf>.npz (xtop = Q*/dkF, p0 = Pi(Q, 0) in unita' 1e-5 su xs = Q/dkF).
Colonne: pin, massimo globale su 0 < Q <= 2 dkF, massimo oltre dkF, cupola = max(Q >= dkF) - valore a dkF (1e-5).
Uso (radice di SLIM): python3 test/integration_audit/schede/massimi.py"""
import glob, os, re
import numpy as np

RUNS = {0.10: ("P0p10_d1e6x", "P0p10_L6tT"), 0.20: ("P0p20_d1e6x", "P0p20_L6tT"), 0.30: "P0p30_L6tT", 0.40: "P0p40_L6tT", 0.50: "P0p50_v30L",
        0.60: "P0p60_d6m",
        0.65: "P0p65_v30L", 0.70: "P0p70_v30L", 0.75: "P0p75_v30L", 0.80: "P0p80_v30L", 0.85: "P0p85_cvugtO", 0.90: "P0p90_hp10drgtO",
        0.95: "P0p95_hp10drsgtL", 0.97: "P0p97_m67ysgtLO"}
M = "out/report_20261103/mini_sct/"


def modo(run):
    try:
        import json
        return json.load(open(f"out/cluster/{run}/config.json"))["thouless_q_mode"]
    except Exception:
        for g in sorted(glob.glob(f"out/cluster/{run}/iter*/density.log"))[-1:]:
            for l in open(g, errors="ignore"):
                if "thouless_q_mode" in l:
                    return l.split()[-1]
        return "?"


def pipe(P, run):
    f = sorted(glob.glob(f"out/cluster/{run}/iter*/density/proxy_pair_pinned.npz"))
    if not f:
        f = sorted(glob.glob(f"out/cluster/{run.rstrip('L')}/iter*/density/proxy_pair_pinned.npz"))
        if not f:
            return None
    f = f[-1]
    it = int(re.search(r"iter(\d+)", f).group(1))
    z = np.load(f, allow_pickle=True)
    qff = np.sqrt(1 + P) - np.sqrt(1 - P)
    q = z["q"] / qff
    g = -z["RePi"][:, int(np.argmin(np.abs(z["omega"])))]
    iff = int(np.argmin(np.abs(q - 1)))
    m = (q > 1e-9) & (q <= 2)
    ig = np.flatnonzero(m)[np.nanargmax(g[m])]
    o = (q >= 1) & (q <= 2)
    io = np.flatnonzero(o)[np.nanargmax(g[o])]
    rr = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f))))
    return f"{rr[6:]} it{it} {modo(rr)}", float(z["pair_q_selected"]) / qff, \
        q[ig], 1e5 * (g[ig] - g[iff]), q[io], 1e5 * (g[io] - g[iff])


def mats(P, suf):
    f = f"{M}M{P:.2f}{suf}.npz"
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        return None
    z = np.load(f)
    xs, p0 = z["xs"], z["p0"]
    i1 = int(np.argmin(np.abs(xs - 1)))
    m = xs <= 2
    ig = np.flatnonzero(m)[np.argmax(p0[m])]
    o = (xs >= 1) & (xs <= 2)
    io = np.flatnonzero(o)[np.argmax(p0[o])]
    return f"M{P:.2f}{suf} it{int(z['k'])}", float(z["xtop"]), xs[ig], p0[ig] - p0[i1], xs[io], p0[io] - p0[i1]


print(f"{'P':>4s}  {'stato':34s} {'pin/dkF':>8s} {'max glob/dkF':>12s} {'sopra dkF':>10s} {'max oltre dkF':>13s} {'cupola':>9s}   (1e-5)")
for P in sorted(RUNS):
    runs = RUNS[P] if isinstance(RUNS[P], tuple) else (RUNS[P],)
    for r in [pipe(P, x) for x in runs] + [mats(P, "w"), mats(P, "w3")]:
        if r:
            nome, pin, qg, hg, qo, ho = r
            print(f"{P:4.2f}  {nome:34s} {pin:8.4f} {qg:12.4f} {hg:10.2f} {qo:13.4f} {ho:9.2f}")
    print()
