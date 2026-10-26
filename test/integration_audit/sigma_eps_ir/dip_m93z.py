#!/usr/bin/env python3
"""Il tuffo di ReSigma_dn alla tangenza nella 0.97 m93z (26 ott): fisico o di quadratura?
L'uscita it1 della m93z aveva ReSigma_dn(k, 0) con un tuffo di -3 a k = kF_up - Q* = 0.8086 (Q* = 0.595); la riga di
Sigma 0.8103 lo prendeva e l'interpolazione in k lo allargava a ~0.2 -> tasca minoritaria occupata -> esplosione (it2).
Qui: Sigma_dn della it1 rifatta sugli stessi ingressi (cube seme out/leonardo_seeds_dressed/P0p97_m93/iter014, coppia
out/cluster/P0p97_m93z/iter001/density/proxy_pair_pinned.npz, tutti i nodi w della produzione con |w| <= 5) su
righe fitte attorno alla tangenza, motore spento (produzione) o acceso (SIGMA_PN_EPS_IR 1e-7).
ReSigma(k, 0) dalla KK della sola finestra |w| <= 5: la parte che varia con k vicino alla tangenza viene da w piccoli
(97% di sigma0 da 0 < w < mu_up, nota 21 ott); il resto e' liscio in k su +-0.1.  (Con w fino a 396 ogni worker usa
~1 GB: 5 worker sforano 4G.)
Uso (dalla radice di SLIM): python3 test/integration_audit/sigma_eps_ir/dip_m93z.py compute off|epsir [WORKERS]
                            python3 test/integration_audit/sigma_eps_ir/dip_m93z.py report"""
import os
import sys

os.environ.update({"SIGMA_PN_PINTMAX": "12", "SIGMA_PN_RING_MODE": "exact_window", "SIGMA_PN_ANGLE_EXACT_CUT": "1",
                   "SIGMA_PN_Q_GL_N": "16", "SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1",
                   "SIGMA_PN_RING_EPS_CORE": "0.002"})
if len(sys.argv) > 2 and sys.argv[1] == "compute" and sys.argv[2] == "epsir":
    os.environ.update({"SIGMA_PN_EPS_IR": "1e-7", "SIGMA_PN_EPS_IR_PPD": "10"})
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import glob  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.getcwd())
from fflo.kramers_kronig import kk_re_pv_linear  # noqa: E402

RUN = "out/cluster/P0p97_m93z/iter001/density"
SEED = "out/leonardo_seeds_dressed/P0p97_m93/iter014/next_cubes"
OUT = "out/report_20261026/dip_m93z"
TANG = 0.8086246
WMAX = 5.0
ROWS = np.array(sorted(set([round(TANG + d, 4) for d in (0, -0.002, 0.002, -0.005, 0.005, -0.01, 0.01, -0.02, 0.02,
                                                         -0.05, 0.05, -0.1, 0.1)] + [0.8103])))
# la cura su 6 righe (un giro di 6 worker): tangenza, +-0.002, riga 0.8103 della produzione, +-0.02, -0.1
ROWS_EPSIR = np.array([0.7086, 0.7886, 0.8066, 0.8086, 0.8103, 0.8286])


def compute(variant, workers):
    from fflo.density import load_seed, memory_safe_im_sigma
    from fflo.sigma_engine import Physics
    seeds = {s: load_seed(Path(glob.glob(os.path.join(SEED, f"A_komega_spin{s}_iter*.npz"))[0])) for s in ("up", "down")}
    p = np.load(os.path.join(RUN, "proxy_pair_pinned.npz"))
    ck = np.load(os.path.join(RUN, "imsigma_down_checkpoint.npz"))
    wa = np.asarray(ck["omega"], float)
    w = wa[np.abs(wa) <= WMAX]
    s = seeds["up"]
    phys = Physics(eps0=float(s.get("eps0", 1.0)), mu_up=s["mu_up"], mu_down=s["mu_dn"], mass=s["mass"], pmf_scale=0.0)
    os.makedirs(OUT, exist_ok=True)
    chk = Path(OUT) / f"ck_{variant}.npz"
    t0 = time.time()
    rows = ROWS if variant == "off" else ROWS_EPSIR
    im = memory_safe_im_sigma(spin="down", cube=seeds["up"], pair_q=np.asarray(p["q"], float),
                              pair_omega=np.asarray(p["omega"], float), pair_a=np.asarray(p["A_pair"], float),
                              k_target=rows, omega_target=w, physics=phys, qff=float(p["pair_q_selected"]),
                              sigma_nk=rows.size, sigma_k_feature_fraction=0.0, n_theta=32, omega_chunk=1000,
                              workers=workers, checkpoint=chk)
    if chk.exists():
        chk.unlink()
    np.savez_compressed(os.path.join(OUT, f"dip_{variant}.npz"), k=rows, w=w, im=im, seconds=time.time() - t0)
    print(f"{variant}: {rows.size} righe x {w.size} w in {time.time() - t0:.0f} s", flush=True)


def re0(w, im):
    """ReSigma(k, 0) dalla sola finestra calcolata (KK lineare; fuori zero: uguale per tutte le righe vicine)"""
    return float(np.interp(0.0, w, kk_re_pv_linear(w, im)))


def report():
    ck = np.load(os.path.join(RUN, "imsigma_down_checkpoint.npz"))
    kp, wp, ip = np.asarray(ck["k_sparse"]), np.asarray(ck["omega"]), np.asarray(ck["im_sparse"])
    m = np.abs(wp) <= WMAX
    wp, ip = wp[m], ip[:, m]
    j = int(np.argmin(np.abs(kp - 0.8103)))
    print(f"produzione it1, riga {kp[j]:.4f}: ReSigma(k,0) dalla finestra {re0(wp, ip[j]):+.4f};  righe vicine: "
          + "  ".join(f"{kp[i]:.4f}: {re0(wp, ip[i]):+.4f}" for i in (j - 1, j + 1)))
    res = {v: np.load(os.path.join(OUT, f"dip_{v}.npz")) for v in ("off", "epsir") if os.path.exists(os.path.join(OUT, f"dip_{v}.npz"))}
    print(f"\n   k        k - tang   " + "".join(f"{v:>26s}" for v in res))
    print(f"                       " + "".join(f"{'ReS(k,0)  ImS(k,-1e-3)':>26s}" for v in res))
    for i, kv in enumerate(ROWS):
        row = f"  {kv:.4f}   {kv - TANG:+.4f}  "
        for v, d in res.items():
            jj = np.flatnonzero(np.abs(d["k"] - kv) < 5e-5)
            if jj.size == 0:
                row += f"   {'-':>9s}  {'-':>11s}"
                continue
            w, im = d["w"], d["im"][jj[0]]
            row += f"   {re0(w, im):+9.4f}  {np.interp(-1e-3, w, im):+11.3e}"
        print(row)


if __name__ == "__main__":
    if sys.argv[1] == "compute":
        compute(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 5)
    else:
        report()
