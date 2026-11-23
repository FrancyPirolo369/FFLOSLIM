#!/usr/bin/env python3
"""ImPi(Q, O) a forza bruta con nodi adattati ai picchi QP, contro la tabella della pipeline (4 nov 2026): i picchi QP sono risolti?
  ImPi(Q, O) = pi sgn(O) int_{[0, O]} de int d2k/(2 pi)^2 A_up(k, e) A_dn(Q - k, O - e)
A dalla stessa Sigma e con la stessa interpolazione del motore (bilineare righe x w, come sigma_eps_ir/brute_sigma.py), g = |ImS| + eta.
In e: geometrica verso i due estremi.  In k, per ogni theta: grappoli attorno al polo di A_up e ai due k dove |Q - k| = polo di A_dn.
In theta: grappoli a 0, a pi e all'angolo di intersezione.  Tabella: iterNNN/pairbuild/pair, cuba: iter(NNN-1)/next_cubes.
Uso (radice di SLIM): python3 test/integration_audit/impi_bruta.py RUN IT [WORKERS]   (RUN in out/cluster)"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, os.getcwd())
import numpy as np

from fflo.density import load_seed

NE = int(os.environ.get("NE", "36"))
NTHB = int(os.environ.get("NTHB", "220"))
NKB = int(os.environ.get("NKB", "60"))
XS = [float(v) for v in os.environ.get("XS", "0.99:1:1.003:1.01:1.03:1.06:1.1").split(":")]
OS = [float(v) for v in os.environ.get("OS", "1e-5:1e-4:1e-3:1e-2:0.1:-1e-4:-1e-3:-1e-2").split(":")]
_C = {}


def setup(run, it):
    for s, name in (("up", "up"), ("dn", "down")):
        c = load_seed(Path(glob.glob(f"out/cluster/{run}/iter{it - 1:03d}/next_cubes/A_komega_spin{name}_iter*.npz")[0]))
        _C[s] = dict(k=np.asarray(c["k"]), w=np.asarray(c["w"]), res=np.asarray(c["res"]), ims=np.asarray(c["ims"]), s0=float(c["sigma0"]),
                     mu=float(c["mu_up"] if s == "up" else c["mu_dn"]), eta=float(c["eta"]))


def righe(s, e):
    c = _C[s]
    re = np.array([np.interp(e, w, r) for w, r in zip(c["w"], c["res"])]) - c["s0"]
    g = np.abs(np.array([np.interp(e, w, v) for w, v in zip(c["w"], c["ims"])])) + c["eta"]
    return re, g


def polo(s, e, re):
    """k > 0 dove il denominatore di A cambia segno (il piu' vicino a kF)"""
    c = _C[s]
    f = e - (c["k"] ** 2 - c["mu"]) - re
    i = np.flatnonzero(np.sign(f[:-1]) * np.sign(f[1:]) < 0)
    if i.size == 0:
        return np.sqrt(c["mu"])
    r = c["k"][i] + (c["k"][i + 1] - c["k"][i]) * f[i] / (f[i] - f[i + 1])
    return float(r[np.argmin(np.abs(r - np.sqrt(c["mu"])))])


def A(s, x, e, re, g):
    c = _C[s]
    f = e - (x * x - c["mu"]) - np.interp(x, c["k"], re)
    gg = np.interp(x, c["k"], g)
    return gg / np.pi / (f * f + gg * gg)


def grappolo(c):
    d = np.geomspace(1e-8, 0.4, NKB)
    return np.concatenate((c - d, c + d, [c]))


def job(a):
    Q, O = a
    sg = 1.0 if O > 0 else -1.0
    ao = abs(O)
    d = np.geomspace(1e-3 * min(ao, 1e-4), 0.5 * ao, NE)
    ee = np.unique(np.concatenate((d, ao - d)))
    base = np.concatenate((np.linspace(1e-3, 4.0, 160), np.geomspace(4.0, 25.0, 25)))
    vals = np.empty(ee.size)
    for ie, e1a in enumerate(ee):
        e1, e2 = sg * e1a, sg * (ao - e1a)
        ru, gu = righe("up", e1)
        rd, gd = righe("dn", e2)
        pu, pd = polo("up", e1, ru), polo("dn", e2, rd)
        h = np.arccos(np.clip((pu * pu + Q * Q - pd * pd) / (2 * pu * Q), -1, 1)) if Q > 0 else 0.0
        g0 = np.geomspace(1e-7, 0.6, NTHB // 3)
        th = np.unique(np.clip(np.concatenate((np.linspace(0, np.pi, NTHB // 2), g0, np.pi - g0, np.abs(h - g0), h + g0, [h])), 0, np.pi))
        per = np.empty(th.size)
        for it, t in enumerate(th):
            c, s = np.cos(t), np.sin(t)
            lst = [base, grappolo(pu)]
            disc = pd * pd - (Q * s) ** 2
            if disc > 0:
                lst += [grappolo(r) for r in (Q * c + np.sqrt(disc), Q * c - np.sqrt(disc)) if r > 1e-4]
            k = np.unique(np.concatenate(lst))
            k = k[(k > 0) & (k < 25.0)]
            p = np.sqrt(np.maximum(k * k - 2 * k * Q * c + Q * Q, 1e-30))
            per[it] = np.trapezoid(k * A("up", k, e1, ru, gu) * A("dn", p, e2, rd, gd), k)
        vals[ie] = 2 * np.trapezoid(per, th) / (2 * np.pi) ** 2
    return sg * np.pi * np.trapezoid(vals, ee)


def main():
    run, it = sys.argv[1], int(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 9
    z = np.load(f"out/cluster/{run}/iter{it:03d}/pairbuild/pair/pair_gamma_table.npz", allow_pickle=True)
    q, w, raw = np.asarray(z["q"]), np.asarray(z["omega"]), np.asarray(z["ImInvGammaRaw"])
    P = float("0." + run.split("_")[0][3:])
    qff = (1 + P) ** 0.5 - (1 - P) ** 0.5
    righe_q = [int(np.argmin(np.abs(q / qff - x))) for x in XS]
    args = [(float(q[j]), float(w[int(np.argmin(np.abs(w - o)))])) for j in righe_q for o in OS]
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(run, it)) as ex:
        v = np.array(list(ex.map(job, args, chunksize=1))).reshape(len(righe_q), len(OS))
    print(f"{run} tabella it{it}, cuba it{it - 1}: bruta / tabella di ImPi(Q, O)")
    print("  Q/QFF    O = " + " ".join(f"{o:9.0e}" for o in OS))
    for a, j in enumerate(righe_q):
        t = np.array([raw[j, int(np.argmin(np.abs(w - o)))] for o in OS])
        print(f"  {q[j] / qff:7.4f}      " + " ".join(f"{x:9.3f}" for x in v[a] / t))
    print("  valori in tabella:")
    for a, j in enumerate(righe_q):
        t = np.array([raw[j, int(np.argmin(np.abs(w - o)))] for o in OS])
        print(f"  {q[j] / qff:7.4f}      " + " ".join(f"{x:9.2e}" for x in t), flush=True)


if __name__ == "__main__":
    main()
