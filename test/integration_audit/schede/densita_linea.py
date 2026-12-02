#!/usr/bin/env python3
"""Linea critica, tutte e due le pipeline: per ogni P il g_c e n_s / n_s^libera (n^libera = mu_s / 4 pi, kF = sqrt(mu_s) imposto).
Frequenze reali: n dai cubi (occupazione = int_{w<0} A), g = -4 pi shift - ln2/2 dal loop.log della stessa iterazione.
Matsubara: n da n(k) = 1/2 + 1/pi int Re G(k, iw) sulle griglie dello stato (schede/lutt2.py), con taglio K1 e coda C/(4 pi K1^2).
  Lo stimatore ha una distorsione nota sul minoritario (griglia dello stato, coda): la misuro P per P portando i cubi della pipeline sulla
  stessa griglia (come cubo_a_sk.py) e confrontando con la densita' vera dei cubi; "corretta" = grezza - distorsione.  Due K1: se le due
  corrette concordano lo stimatore regge, la differenza e' la barra.
Uso (radice di SLIM): NWT=56 WT_MAX=200 NKT=32 KR=8 python3 test/integration_audit/schede/densita_linea.py"""
import glob, os, re, sys
import numpy as np
sys.argv = ["x"]
sys.path[:0] = ["test", "test/integration_audit", "test/integration_audit/schede"]
import sct_radiale as s
import lutt2
from static_gamma import sigma_iw_rows, sigma_const, load_cube

R = "out/report_20261103/mini_sct/"
# P, run della pipeline (pin sul massimo dove c'e'), iterazione con le cube in locale
PIPE = [(0.10, "P0p10_L6tM", 2), (0.20, "P0p20_L6tM", 5), (0.30, "P0p30_L6tT", 5), (0.40, "P0p40_L6tM", 17), (0.50, "P0p50_v30L", 16),
        (0.65, "P0p65_v30L", 8), (0.70, "P0p70_v30L", 16), (0.75, "P0p75_v30L", 8), (0.80, "P0p80_v30L", 8), (0.85, "P0p85_cvugtO", 10),
        (0.90, "P0p90_hp10drgtO", 16), (0.95, "P0p95_hp10drsgt", 12), (0.97, "P0p97_m67ysgtLO", 15)]
# run da preferire se in locale (pin sul massimo, quelle del quadro); iterazione = l'ultima con le cube
PREF = {0.60: "P0p60_v30L", 0.95: "P0p95_hp10drsgtL"}


def ultima(run):
    it = [int(re.search(r"iter(\d+)", d).group(1)) for d in glob.glob(f"out/cluster/{run}/iter*/next_cubes")
          if glob.glob(f"{d}/A_komega_spinup*.npz") and glob.glob(f"{d}/A_komega_spindown*.npz")]
    return max(it) if it else None


_p = dict((P, (r, i)) for P, r, i in PIPE)
for P, r in PREF.items():
    if ultima(r):
        _p[P] = (r, ultima(r))
PIPE = sorted((P, r, ultima(r) or i) for P, (r, i) in _p.items())
SUF = ["w3", "w2", "w", "f2"]          # stato Matsubara da usare: il primo che c'e' (non vuoto)
K1S = (4.0, 8.0)


G_PIPE = {0.10: -2.448, 0.20: -1.412, 0.30: -0.5851, 0.40: 0.113, 0.50: 0.442, 0.60: 0.6854, 0.65: 0.840, 0.70: 1.002, 0.75: 1.148, 0.80: 1.370, 0.85: 1.528,
          0.90: 1.694, 0.95: 1.936, 0.97: 1.990}   # quadro (pin sul massimo, 5 nov); .30 = L6tT, pin qff-or-zero
CONV = {0.20: "pipe0.20_w", 0.40: "pipe0.40_L6tM17_w", 0.65: "pipe0.65_w", 0.70: "pipe0.70_w", 0.75: "pipe0.75_w", 0.80: "pipe0.80_w", 0.85: "pipe0.85_w"}


def g_pipe(run, it):
    g = None
    if not os.path.exists(f"out/cluster/{run}/loop.log"):
        return None
    for l in open(f"out/cluster/{run}/loop.log", errors="ignore"):
        m = re.search(r"iter (\d+) PAIR: .*shift=([-+\d.eE]+)", l)
        if m and int(m.group(1)) == it:
            g = -4 * np.pi * float(m.group(2)) - 0.5 * np.log(2)
    return g


def n_cubi(run, it, P):
    o = []
    for sp, mu in (("up", 1 + P), ("down", 1 - P)):
        c = np.load(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{sp}_*.npz")[0], allow_pickle=True)
        k, w, A = np.asarray(c["k"]), np.asarray(c["w"]), np.asarray(c["A"])
        occ = np.array([np.trapezoid(np.where(w[i] <= 0, A[i], 0.0), w[i]) for i in range(k.size)])
        o.append(np.trapezoid(occ * k, k) / (2 * np.pi) / (mu / (4 * np.pi)))
    return o


def stato_cubi(P, run, it):
    """come cubo_a_sk.py, in memoria"""
    st = {"wt": s.WT}
    for sp, nome, mu in (("u", "up", 1 + P), ("d", "down", 1 - P)):
        cb = load_cube(glob.glob(f"out/cluster/{run}/iter{it:03d}/next_cubes/A_komega_spin{nome}*.npz")[0])
        c, c1, _ = sigma_const(cb["w"], cb["ReS"], cb["ImS"])
        S = c[:, None] + 1j * c1[:, None] * s.WT[None, :] + sigma_iw_rows(cb["w"], cb["ImS"], s.WT) - cb["sigma0"]
        re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(cb["k"].size)]) - cb["sigma0"]
        kk = s.griglia_k(np.sqrt(mu))
        j = np.clip(np.searchsorted(cb["k"], kk) - 1, 0, cb["k"].size - 2)
        t = np.clip((kk - cb["k"][j]) / (cb["k"][j + 1] - cb["k"][j]), 0, 1)
        d = ((1 - t)[:, None] * S[j] + t[:, None] * S[j + 1]).T
        r0 = float(((1 - t) * re0[j] + t * re0[j + 1])[s.NKT])
        d = d - r0
        st["k" + sp], st["d" + sp] = kk, d.real + 1j * np.minimum(d.imag, 0.0)
    return st


def stima(z, P):
    out = []
    for K1 in K1S:
        lutt2.K1 = K1
        nu, nd, *_ = lutt2.stato(z, P)
        out.append((nu, nd))
    return out


def stato_m(P):
    for suf in SUF:
        f = f"{R}M{P:.2f}{suf}.npz"
        if os.path.exists(f) and os.path.getsize(f) > 0:
            return suf, np.load(f)
    return None, None


righe, dist = [], {}
for P, run, it in PIPE:
    nc = n_cubi(run, it, P)
    if P in CONV:
        e = stima(np.load(f"{R}da_pipeline/{CONV[P]}.npz"), P)          # cubi gia' portati sulla griglia w (cubo_a_sk.py)
    elif os.environ.get("CONVERTI", "0") == "1":
        e = stima(stato_cubi(P, run, it), P)
    else:
        e = None
    if e is not None:
        dist[P] = [(a - nc[0], b - nc[1]) for a, b in e]
    gp = g_pipe(run, it)
    righe.append(f"  {P:.2f}  pipeline {run:18s} it{it:<3d} g {G_PIPE[P]:+.4f} (loop.log {gp if gp is not None else float('nan'):+.4f})   n_up/lib {nc[0]:.4f}  n_dn/lib {nc[1]:.4f}"
                 + (f"   | stimatore sugli stessi cubi K1=4: {e[0][0]:.3f} {e[0][1]:.3f}  K1=8: {e[1][0]:.3f} {e[1][1]:.3f}" if e else ""))
    print(righe[-1], flush=True)
print()
PS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97]
pd = np.array(sorted(dist))
for P in PS:
    suf, z = stato_m(P)
    if z is None:
        print(f"  {P:.2f}  Matsubara: nessuno stato w in locale")
        continue
    e = stima(z, P)
    # distorsione: quella misurata alla stessa P, altrimenti interpolata fra le P vicine
    dd = [[np.interp(P, pd, [dist[p][i][j] for p in pd]) for j in (0, 1)] for i in (0, 1)]
    cor = [(e[i][0] - dd[i][0], e[i][1] - dd[i][1]) for i in (0, 1)]
    print(f"  {P:.2f}  Matsubara M{P:.2f}{suf:3s}  grezza K1=4: {e[0][0]:.3f} {e[0][1]:.3f}  K1=8: {e[1][0]:.3f} {e[1][1]:.3f}"
          f"   | corretta K1=4: {cor[0][0]:.3f} {cor[0][1]:.3f}  K1=8: {cor[1][0]:.3f} {cor[1][1]:.3f}"
          f"{'' if P in dist else '  (distorsione interpolata)'}", flush=True)
