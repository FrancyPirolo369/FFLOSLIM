#!/usr/bin/env python3
"""UN passo del ciclo Matsubara (sct_poli, ricetta poliD_nw1120_v1, d fissa = d*) partendo dallo stato in FREQUENZE REALI alla stessa d
(30 nov 2026).  Se le due mappe fossero uguali, il passo lascerebbe lo stato rf dov'e'; se il passo lo porta verso lo stato Matsubara,
la differenza sta nella mappa (bolla dinamica Gamma(Q, iO) o integrale di Sigma), nella regione dove si sposta.
Stato rf: ultima cuba della run, trasformata spettrale esatta delle righe (come ibrido_rf_mats.StatoPtab), portata sulle griglie
(k, w) della ricetta Matsubara.  Sigma del passo calcolata solo ad alcuni k (|k - kF| = 0, +-0.1, +-0.3, +1, +3) e a tutti i w.
Uso (da X_FFLO_SLIM, con la ricetta sorgente; vedi lancia_passo_mats_su_rf.sh):
  P=0.45 RUN=P0p45_pkA DSTAR=2.491676e-5 MATS=out/report_20261103/mini_sct/M0.45poliV2p49em5r286243.npz python3 test/integration_audit/passo_mats_su_rf.py"""
import glob
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import numpy as np                                                  # noqa: E402
from scipy.interpolate import RectBivariateSpline, CubicSpline      # noqa: E402
import mini_sct as m                                                # noqa: E402
import sct_radiale as sr                                            # noqa: E402
import sct_poli as sp                                               # noqa: E402
import static_gamma as sg                                           # noqa: E402

P = float(os.environ["P"])
RUN, DSTAR, FM = os.environ["RUN"], float(os.environ["DSTAR"]), os.environ["MATS"]
ku, kd = np.sqrt(1 + P), np.sqrt(1 - P)
WT = sp.WT
WTAB = np.geomspace(min(1e-9, WT[0]), max(2000.0, WT[-1]), 140)


def tab_rf(cubo):
    cb = sg.load_cube(cubo)
    k = cb["k"]
    re0 = np.array([np.interp(0.0, cb["w"][r], cb["ReS"][r]) for r in range(k.size)]) - cb["sigma0"]
    S = sg.sigma_iw_rows(cb["w"], cb["ImS"], np.concatenate(([1e-11], WTAB)))
    D = S[:, 1:] - S[:, :1].real + re0[:, None]
    lw = np.log(WTAB)
    return (RectBivariateSpline(k, lw, D.real, kx=3, ky=3, s=0), RectBivariateSpline(k, lw, D.imag, kx=3, ky=3, s=0), CubicSpline(k, re0))


def su_griglie(tab, kk):
    rr, ri, c0 = tab
    K, X = np.broadcast_arrays(kk[None, :], np.log(WT)[:, None])
    return rr.ev(K, X) + 1j * ri.ev(K, X), c0(kk)


it = max(int(d.split("iter")[-1][:3]) for d in glob.glob(f"out/cluster/{RUN}/iter*/next_cubes"))
z = {"wt": WT}
for spec, nome, kf in (("u", "up", ku), ("d", "down", kd)):
    tab = tab_rf(glob.glob(f"out/cluster/{RUN}/iter{it:03d}/next_cubes/A_komega_spin{nome}_iter*.npz")[0])
    kk = sr.griglia_k(kf)
    d, d0 = su_griglie(tab, kk)
    r0 = float(tab[2](kf))
    z["k" + spec], z["d" + spec], z["d0" + spec] = kk, d - r0, (d0 - r0) + 0j
tu, td = sp.carica_stato(z, ku, kd)
zm = np.load(FM)
tmu, tmd = sp.carica_stato(zm, ku, kd)
m.DELTA = DSTAR
t0 = time.time()
info = sp.parte_gamma(tu, td, P, "max")
print(f"P {P}: stato rf {RUN} it{it} -> un passo Matsubara a d {DSTAR:.4e}: g del passo {info['g']:+.5f}, Q*/Q_FF {info['xtop']:.4f}, "
      f"cupola {info['cupola']:.2f}e-5  ({time.time() - t0:.0f} s)", flush=True)

OFF = np.array([0.0, -0.1, 0.1, -0.3, 0.3, 1.0, 3.0])
WS = np.array([0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
risultati = {}
for spec, part, kf, tin, tm in (("up", "dn", ku, tu, tmu), ("dn", "up", kd, td, tmd)):
    ks = kf + OFF
    sp._P["ks_" + part] = ks
    sp._P["AS_" + part] = sp._prep_AS(part, ks)
    t1 = time.time()
    with sp._pool() as ex:
        ss = np.array(list(ex.map(sp._sig_w, [(part, j) for j in range(-1, WT.size)], chunksize=1))).T     # (Nk, 1 + NWT)
    Dp = (ss[:, 1:] - ss[0, 0]).T                                                                          # (NWT, Nk), meno Sigma(kF, 0)
    # ingresso rf e stato Matsubara agli stessi k (spline in k sulle loro griglie)
    def a_k(t, ks_):
        return np.array([[np.interp(kx, t["k"], t["d"][iw].real) + 1j * np.interp(kx, t["k"], t["d"][iw].imag) for kx in ks_] for iw in range(WT.size)])
    Din, DM = a_k(tin, ks), a_k(tm, ks)
    risultati[spec] = dict(ks=ks, Dp=Dp, Din=Din, DM=DM)
    print(f"\n  Sigma_{spec} ({time.time() - t1:.0f} s).  Tre colonne per k: rf (ingresso) | passo Matsubara | Matsubara (punto fisso); "
          f"quota = (passo - rf)/(Mats - rf)", flush=True)
    for comp, f_ in (("-Im D", lambda x: -x.imag), ("Re D", lambda x: x.real)):
        print(f"   {comp}:   w = " + "  ".join(f"{w_:>22.3g}" for w_ in WS))
        for i, off in enumerate(OFF):
            cells, quote = [], []
            for w_ in WS:
                iw = int(np.argmin(np.abs(np.log(WT / w_))))
                a, b, c = f_(Din[iw, i]), f_(Dp[iw, i]), f_(DM[iw, i])
                cells.append(f"{a:7.4f}|{b:7.4f}|{c:7.4f}")
                quote.append((b - a) / (c - a) if abs(c - a) > 1e-4 * max(1.0, abs(a)) else np.nan)
            print(f"     k-kF {off:+4.1f}: " + "  ".join(cells))
            print(f"               quota " + "  ".join(f"{q:>22.2f}" for q in quote))
np.savez(os.environ.get("OUT", f"out/integration_audit/ibrido_dg/passo_mats_su_rf_P{P:.2f}.npz"), wt=WT, g=info["g"],
         **{f"{s_}_{k_}": v for s_, d_ in risultati.items() for k_, v in d_.items()})
print(f"\nfatto in {time.time() - t0:.0f} s")
