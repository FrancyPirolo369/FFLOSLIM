#!/usr/bin/env python3
"""ImSigma_s(k, w) a piccole w a forza bruta, a k qualsiasi e con eta del partner a scelta (4 nov 2026).
Per decidere da dove viene il quasi lineare di Gamma(iw) sotto 1e-5: riga della cuba non a kF, eta delle cube, o nodi.
Formule di sigma_eps_ir/brute_sigma.py, A_pair congelata (proxy_pair_pinned), partner = cuba dell'iterazione prima con
g = |ImS| + eta.  Griglia in e geometrica fino a e_min, Q solo dove la cinematica a basse energie lo permette.
Uso (radice di SLIM): python3 test/integration_audit/sigma_kf_eta.py RUN IT SPIN dk1:dk2 eta1:eta2 [WORKERS]
dk = k - kF del proprio spin.  Stampa |ImSigma| a +-w, media e alfa locale; salva out/report_20261103/ring_cap/sigma_kf_<RUN>_<SPIN>.npz"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "test/integration_audit/sigma_eps_ir")
import numpy as np

import brute_sigma as bs

TARGET = np.array([1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
EPS_MIN = float(os.environ.get("EPS_MIN", "1e-9"))
PPD = int(os.environ.get("PPD", "12"))


def job(a):
    q, eps = a
    return [bs.t_of(q, e) for e in eps]


def main():
    run, it, spin = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    dks = [float(x) for x in sys.argv[4].split(":")]
    etas = [float(x) for x in sys.argv[5].split(":")]
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 10
    pr = np.load(os.environ.get("PAIR_PINNED") or os.path.join("out/cluster", run, f"iter{it:03d}", "density", "proxy_pair_pinned.npz"))
    cube = np.load(glob.glob(os.path.join("out/cluster", run, f"iter{it:03d}", "next_cubes", f"A_komega_spin{spin}_iter*.npz"))[0], allow_pickle=True)
    mu, md = float(cube["mu_up"]), float(cube["mu_dn"])
    kfs, kfp = (np.sqrt(mu), np.sqrt(md)) if spin == "up" else (np.sqrt(md), np.sqrt(mu))
    qff = np.sqrt(mu) - np.sqrt(md)
    qr, wr, ar = np.asarray(pr["q"]), np.asarray(pr["omega"]), np.asarray(pr["A_pair"])
    wmax = 1.15 * TARGET.max()
    n = int(np.log10(wmax / EPS_MIN) * PPD)
    eps = np.unique(np.concatenate((-np.geomspace(EPS_MIN, wmax, n), [0.0], np.geomspace(EPS_MIN, wmax, n))))
    qlo, qhi = 0.5 * qff, kfs + kfp + 0.1
    qn, qw, apq = [], [], []
    for j in range(qr.size - 1):
        lo, hi = qr[j], qr[j + 1]
        if hi < qlo or lo > qhi:
            continue
        x, wg = np.polynomial.legendre.leggauss(16 if hi <= 1.5 * qff else 6)
        qq = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        fr = (qq - lo) / (hi - lo)
        qn.append(qq); qw.append(0.5 * (hi - lo) * wg)
        apq.append((1 - fr)[:, None] * ar[j][None, :] + fr[:, None] * ar[j + 1][None, :])
    qn, qw, apq = np.concatenate(qn), np.concatenate(qw), np.concatenate(apq)
    print(f"{run} it{it} spin {spin}: kF {kfs:.5f}, Q {qn.size} nodi in [{qlo:.3f}, {qhi:.3f}], e {eps.size} nodi", flush=True)
    kc = np.asarray(cube["k"])
    store = {}
    for dk in dks:
        for eta in etas:
            os.environ["BRUTE_ETA"] = f"{eta:.15g}"
            k = kfs + dk
            with ProcessPoolExecutor(workers, initializer=bs.setup, initargs=(run, it, spin, k)) as ex:
                T = np.array(list(ex.map(job, [(q, eps) for q in qn], chunksize=4)))
            ic = int(np.argmin(np.abs(kc - k)))
            res = []
            for wt in np.concatenate((TARGET, -TARGET)):
                lo, hi = (0.0, wt) if wt > 0 else (wt, 0.0)
                sg = 1.0 if wt > 0 else -1.0
                seg = np.unique(np.concatenate(([lo, hi], wr[(wr > lo) & (wr < hi)], np.linspace(lo, hi, 401), wt + eps[(wt + eps > lo) & (wt + eps < hi)])))
                ap = np.array([np.interp(seg, wr, a) for a in apq])
                ts = np.array([np.interp(seg - wt, eps, t) for t in T])
                res.append(float(np.abs(np.sum(-(1 / (4 * np.pi)) * qn * qw * np.trapezoid(ap * ts, seg, axis=1) * sg))))
            res = np.array(res).reshape(2, -1)
            med = res.mean(axis=0)
            cub = np.array([0.5 * (abs(np.interp(w, cube["w"][ic], cube["ImS"][ic])) + abs(np.interp(-w, cube["w"][ic], cube["ImS"][ic]))) for w in TARGET])
            print(f"\n dk {dk:+.2e}  eta partner {eta:.0e}  (riga cuba dk {kc[ic] - kfs:+.1e})")
            print("   w          " + " ".join(f"{w:9.0e}" for w in TARGET))
            print("   |ImS| media " + " ".join(f"{v:9.2e}" for v in med))
            print("   cuba riga   " + " ".join(f"{v:9.2e}" for v in cub))
            print("   alfa locale        " + " ".join(f"{np.log(med[i + 1] / med[i]) / np.log(TARGET[i + 1] / TARGET[i]):9.2f}" for i in range(TARGET.size - 1)), flush=True)
            store[f"dk{dk:+.2e}_eta{eta:.0e}"] = med
    np.savez(f"out/report_20261103/ring_cap/sigma_kf_{run}_{spin}{os.environ.get('TAG', '')}.npz", w=TARGET, **store)


if __name__ == "__main__":
    main()
