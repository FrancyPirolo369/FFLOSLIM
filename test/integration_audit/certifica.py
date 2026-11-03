#!/usr/bin/env python3
"""Certificato di un punto della linea critica: lo decide il programma, non un'etichetta a mano (2026-11-03).
Per ogni run (cartella con loop.log e iterNNN/):
  - g per iterazione dal loop.log (riga PAIR: g = -4 pi shift - ln2/2), sigma0 del minoritario da iterNNN/density.log;
  - deriva sulle ultime N_FIT iterazioni: pendenza del fit lineare e Aitken sugli ultimi tre passi (solo se i rapporti
    fra passi consecutivi stanno in (0, 0.8), cioe' convergenza geometrica davvero in corso);
  - sulle ultime due cube (ingresso e uscita dell'ultima iterazione): P_eff misurata (densita' integrate) e residuo di
    punto fisso |uscita - ingresso| / alpha su sigma0_dn e su ImSigma_dn a kF_dn, |w| < 1 (il mescolamento nasconde
    il passo grezzo di un fattore alpha);
  - esatto in Matsubara (test/static_gamma.py, out/report_20261103/exact/exact_<run>_outNNN.npz) sulla cuba
    d'ingresso dell'ultima tabella (= errore d'integrazione della tabella) e sull'ultima cuba (= g dello stato finale).
CERTIFICATO se |pendenza| < 5e-4/it, deriva residua < 3e-3, |passo grezzo sigma0_dn| < 0.25, residuo ImSigma < 2%.
Valore = esatto sull'ultima cuba (tabella se manca) + deriva residua; barra = |deriva residua| + 1e-3.
Uso (dalla radice di SLIM): python3 test/integration_audit/certifica.py out/cluster/P0p75_v30L [altre run]"""
import glob
import json
import os
import re
import sys

import numpy as np

EXACT = "out/report_20261103/exact"
N_FIT = 4
SLOPE_MAX, DRIFT_MAX, S0_RAW_MAX, IMS_RES_MAX = 5e-4, 3e-3, 0.25, 0.02
gc = lambda s: -4.0 * np.pi * s - 0.5 * np.log(2.0)


def g_per_iter(run):
    g = {}
    for line in open(os.path.join(run, "loop.log"), errors="replace"):
        m = re.search(r"=== iter (\d+) PAIR: .*shift=(\S+)", line)
        if m:
            g[int(m.group(1))] = gc(float(m.group(2)))      # una ripartenza riscrive l'iterazione: vale l'ultima
    return g


def s0dn_per_iter(run):
    out = {}
    for d in glob.glob(os.path.join(run, "iter[0-9]*")):
        f = os.path.join(d, "density.log")
        if not os.path.exists(f):
            continue
        pairs = re.findall(r"\[sigma0-audit\] mu=(\S+) sigma0=(\S+)", open(f, errors="replace").read())[:2]
        if len(pairs) == 2:
            out[int(d[-3:])] = float(min(pairs, key=lambda p: float(p[0]))[1])
    return out


def cube(run, it, spin):
    f = glob.glob(os.path.join(run, f"iter{it:03d}", "next_cubes", f"A_komega_spin{spin}_iter*.npz"))
    return np.load(f[0], allow_pickle=True) if f else None


def density(c):
    k, w, A = np.asarray(c["k"]), np.asarray(c["w"]), np.asarray(c["A"])
    n = np.array([np.trapezoid(np.where(w[i] <= 0.0, A[i], 0.0), w[i]) for i in range(k.size)])
    return np.trapezoid(k * n, k) / (2.0 * np.pi)


def ims_residual(cin, cout):
    """max |ImS_out - ImS_in| / max |ImS_in| sulla riga a kF_dn, |w| < 1 (griglie per riga: interpolo su quella d'ingresso)."""
    k = np.asarray(cin["k"])
    i = int(np.argmin(np.abs(k - np.sqrt(float(cin["mu_dn"])))))
    wi, si = np.asarray(cin["w"])[i], np.asarray(cin["ImS"])[i]
    m = np.abs(wi) < 1.0
    so = np.interp(wi[m], np.asarray(cout["w"])[i], np.asarray(cout["ImS"])[i])
    return float(np.max(np.abs(so - si[m])) / max(np.max(np.abs(si[m])), 1e-12))


def exact_g(run, it):
    f = os.path.join(EXACT, f"exact_{os.path.basename(run.rstrip('/'))}_out{it:03d}.npz")
    if not os.path.exists(f):
        return np.nan
    e = np.load(f)
    q, r, qff = np.asarray(e["q"]), np.asarray(e["re_inv_exact"]), float(e["qff"])
    return gc(max(r[int(np.argmin(np.abs(q)))], r[int(np.argmin(np.abs(q - qff)))]))   # regola 2D: Q = 0 o Q_FF


def certify(run):
    g, s0 = g_per_iter(run), s0dn_per_iter(run)
    its = sorted(g)
    last = its[-1]
    cfg = os.path.join(run, "config.json")
    alpha = float(json.load(open(cfg)).get("alpha", 0.4)) if os.path.exists(cfg) else 0.4
    gl = np.array([g[i] for i in its[-N_FIT:]])
    slope = float(np.polyfit(np.arange(gl.size), gl, 1)[0]) if gl.size >= 3 else np.nan
    drift = np.nan
    if len(its) >= 4:
        d = np.diff([g[i] for i in its[-4:]])
        r = d[1:] / np.where(d[:-1] == 0.0, np.nan, d[:-1])
        if np.all((r > 0.0) & (r < 0.8)):
            drift = float(d[-1] * r[-1] / (1.0 - r[-1]))             # Aitken: somma dei passi che mancano
    if not np.isfinite(drift):
        drift = 4.0 * slope if abs(slope) >= SLOPE_MAX else 0.5 * float(np.ptp(gl))   # in deriva lineare / rumore
    res = {"run": os.path.basename(run.rstrip("/")), "last": last, "g_tab": g[last], "slope": slope, "drift": drift}
    s0l = [s0[i] for i in its[-N_FIT:] if i in s0]
    res["s0dn"] = s0.get(last, np.nan)
    res["s0_raw"] = (s0l[-1] - s0l[-2]) / alpha if len(s0l) >= 2 else np.nan
    cin = {sp: cube(run, last - 1, sp) for sp in ("up", "down")}
    cout = {sp: cube(run, last, sp) for sp in ("up", "down")}
    peff = lambda c: (density(c["up"]) - density(c["down"])) / (density(c["up"]) + density(c["down"]))
    res["peff"] = peff(cout) if all(v is not None for v in cout.values()) else np.nan
    res["peff_in"] = peff(cin) if all(v is not None for v in cin.values()) else np.nan
    res["ims_raw"] = (ims_residual(cin["down"], cout["down"]) / alpha
                      if cin["down"] is not None and cout["down"] is not None else np.nan)
    res["ex_in"], res["ex_out"] = exact_g(run, last - 1), exact_g(run, last)
    res["integ"] = res["ex_in"] - g[last]
    base = res["ex_out"] if np.isfinite(res["ex_out"]) else g[last]
    res["value"], res["err"] = base + drift, abs(drift) + 1e-3
    checks = {"pendenza": abs(slope) < SLOPE_MAX, "deriva": abs(drift) < DRIFT_MAX,
              "sigma0": not (abs(res["s0_raw"]) >= S0_RAW_MAX), "ImSigma": not (res["ims_raw"] >= IMS_RES_MAX),
              "esatto": np.isfinite(res["ex_out"])}
    res["fail"] = [k for k, ok in checks.items() if not ok]
    res["traj"] = " ".join(f"{g[i]:.4f}" for i in its[-6:])
    return res


if __name__ == "__main__":
    rows = [certify(r) for r in sys.argv[1:]]
    for r in rows:
        stato = "CERTIFICATO" if not r["fail"] else "PROVVISORIO (" + ", ".join(r["fail"]) + ")"
        print(f"== {r['run']}  it{r['last']}  P_eff {r['peff']:.4f} (ingresso {r['peff_in']:.4f})  ->  {stato}")
        print(f"   g tabella ultime it: {r['traj']}   pendenza {r['slope']:+.5f}/it   deriva residua {r['drift']:+.4f}")
        print(f"   esatto: ingresso ultima tabella {r['ex_in']:+.4f} (tabella - esatto {-r['integ']:+.4f}), ultima cuba {r['ex_out']:+.4f}")
        print(f"   sigma0_dn {r['s0dn']:+.3f}, passo grezzo {r['s0_raw']:+.3f}; residuo grezzo ImSigma_dn(kF) {100 * r['ims_raw']:.2f}%")
        print(f"   g_c = {r['value']:+.4f} +- {r['err']:.4f}")
    if len(rows) >= 3:
        print("\ncurvatura locale D = g(P) - interpolazione lineare dei vicini, in P_eff:")
        rows.sort(key=lambda r: r["peff"])
        for a, b, c in zip(rows, rows[1:], rows[2:]):
            t = (b["peff"] - a["peff"]) / (c["peff"] - a["peff"])
            print(f"   {b['run']:16s} P_eff {b['peff']:.4f}: D = {b['value'] - (a['value'] + t * (c['value'] - a['value'])):+.4f}")
