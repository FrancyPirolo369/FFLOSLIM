#!/usr/bin/env python3
"""ImSigma_spin(k, w) dal motore di produzione (sigma_engine, via density.memory_safe_im_sigma) su uno stato, a righe
e w scelti, con o senza i nodi in eps fitti verso 0 (26 ott).  Stessi ingressi della forza bruta (brute_sigma.py) e
ambiente di Sigma della ricetta (run_test + config cv/d6m/m68y: pintmax 12, exact_window, taglio esatto, GL 16, celle,
unione Omega, nucleo dei picchi 0.002).
Varianti: off (FFLO_CODE con l'opzione spenta = produzione), epsir (SIGMA_PN_EPS_IR 1e-7, 10 per decade).
Uso (dalla radice di SLIM; FFLO_CODE = copia di prova di fflo, facoltativo): python3 test/integration_audit/sigma_eps_ir/engine_sigma.py RUN IT SPIN K1:K2 W1:W2:.. VARIANTE [WORKERS]
Uscita: out/report_20261026/sigma_multi/engine_<RUN>_<spin>_<VARIANTE>.npz"""
import os
import sys

os.environ.update({"SIGMA_PN_PINTMAX": "12", "SIGMA_PN_RING_MODE": "exact_window", "SIGMA_PN_ANGLE_EXACT_CUT": "1",
                   "SIGMA_PN_Q_GL_N": "16", "SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1",
                   "SIGMA_PN_RING_EPS_CORE": "0.002"})
VARIANTS = {"off": {}, "epsir": {"SIGMA_PN_EPS_IR": "1e-7", "SIGMA_PN_EPS_IR_PPD": "10"}}
os.environ.update(VARIANTS[sys.argv[6]])
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import glob  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.environ.get("FFLO_CODE", os.getcwd()))
from fflo.density import load_seed, memory_safe_im_sigma  # noqa: E402
from fflo.sigma_engine import Physics  # noqa: E402

OUT = "out/report_20261026/sigma_multi"


def main():
    run, it, spin = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rows = np.array(sorted(float(x) for x in sys.argv[4].split(":")))
    w = np.array(sorted(float(x) for x in sys.argv[5].split(":")))
    variant = sys.argv[6]
    workers = int(sys.argv[7]) if len(sys.argv) > 7 else 2
    cdir = os.path.join("out/cluster", run, f"iter{it - 1:03d}", "next_cubes")
    seeds = {s: load_seed(Path(glob.glob(os.path.join(cdir, f"A_komega_spin{s}_iter*.npz"))[0])) for s in ("up", "down")}
    p = np.load(os.path.join("out/cluster", run, f"iter{it:03d}", "density", "proxy_pair_pinned.npz"))
    s = seeds["up"]
    phys = Physics(eps0=float(s.get("eps0", 1.0)), mu_up=s["mu_up"], mu_down=s["mu_dn"], mass=s["mass"], pmf_scale=0.0)
    os.makedirs(OUT, exist_ok=True)
    chk = Path(OUT) / f"ck_{run}_{spin}_{variant}.npz"
    t0 = time.time()
    im = memory_safe_im_sigma(
        spin=spin, cube=seeds["down" if spin == "up" else "up"], pair_q=np.asarray(p["q"], float),
        pair_omega=np.asarray(p["omega"], float), pair_a=np.asarray(p["A_pair"], float), k_target=rows, omega_target=w,
        physics=phys, qff=float(p["pair_q_selected"]), sigma_nk=rows.size, sigma_k_feature_fraction=0.0, n_theta=32,
        omega_chunk=1000, workers=workers, checkpoint=chk)
    if chk.exists():
        chk.unlink()
    np.savez_compressed(os.path.join(OUT, f"engine_{run}_{spin}_{variant}.npz"), k=rows, w=w, im=im,
                        seconds=time.time() - t0)
    print(f"{run} {spin} {variant}: {rows.size} righe x {w.size} w in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
