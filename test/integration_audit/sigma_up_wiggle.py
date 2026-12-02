#!/usr/bin/env python3
"""Ondulazione di -ImSigma_up a kF_up (2026-10-08): stessa riga, griglia fine in omega (0.05-0.6), n_theta 32/64/128,
finestra a celle spenta e accesa.  Se l'ondulazione dipende da n_theta e' il campionamento angolare dei poli stretti
del minoritario (fermione interno di Sigma_up), che le tabelle dei poli escludono quando dF/dp e' piccola.
Stato: come sigma_audit.py (cube iter{IT-1}, tabella spostata della snap iter IT).
Uso (dalla radice di SLIM, tetto di memoria): python3 test/integration_audit/sigma_up_wiggle.py --run P0p90_L6c --it 3"""
from __future__ import annotations

import os

os.environ.setdefault("SIGMA_PN_PINTMAX", "12")
os.environ.setdefault("SIGMA_PN_RING_MODE", "exact_window")
os.environ.setdefault("SIGMA_PN_ANGLE_EXACT_CUT", "1")
os.environ.setdefault("SIGMA_PN_Q_GL_N", "16")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sigma_audit as sa  # noqa: E402
from fflo.density import memory_safe_im_sigma  # noqa: E402


VARIANTS = {   # nome: (variabili d'ambiente, n_theta)
    "base32": ({"SIGMA_PN_CELL_WINDOW": "0"}, 32),
    "base128": ({"SIGMA_PN_CELL_WINDOW": "0"}, 128),
    "cell32": ({"SIGMA_PN_CELL_WINDOW": "1"}, 32),
    "cell128": ({"SIGMA_PN_CELL_WINDOW": "1"}, 128),
    "tail": ({"SIGMA_PN_CELL_WINDOW": "0", "SIGMA_PN_TAILCELL": "0.005"}, 32),
    "epscore": ({"SIGMA_PN_CELL_WINDOW": "0", "SIGMA_PN_EPS_CORE_DW": "5e-4"}, 32),
    "qgl32": ({"SIGMA_PN_CELL_WINDOW": "0", "SIGMA_PN_Q_GL_N": "32"}, 32),
    "ring2": ({"SIGMA_PN_CELL_WINDOW": "0", "SIGMA_PN_EXACT_WINDOW_GAMMA": "32", "SIGMA_PN_RING_NWIN": "96"}, 32),
    "union32": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 32),
    "union64": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 64),
    "union128": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 128),
    "uniontail": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1", "SIGMA_PN_TAILCELL": "0.005"}, 32),
    # finestra a celle con TUTTE le radici (anche i rami piatti del minoritario), 2026-10-08
    "all32": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 32),
    "all64": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 64),
    "all128": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 128),
    "all48": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 48),
    "all96": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 96),
    "all256": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 256),
    "all40": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 40),
    "all80": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1"}, 80),
    # + nucleo fitto nella griglia in energia delle tabelle dei poli
    "core32": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1", "SIGMA_PN_RING_EPS_CORE": "2e-3"}, 32),
    "core64": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1", "SIGMA_PN_RING_EPS_CORE": "2e-3"}, 64),
    "core128": ({"SIGMA_PN_CELL_WINDOW": "1", "SIGMA_PN_OMEGA_UNION": "1", "SIGMA_PN_RING_EPS_CORE": "2e-3"}, 128),
}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="P0p90_L6c")
    ap.add_argument("--it", type=int, default=3)
    ap.add_argument("--base", default=os.path.join(HERE, "out", "cluster"))
    ap.add_argument("--variant", default="")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    outdir = Path(HERE) / "out" / "integration_audit" / "upwiggle"
    outdir.mkdir(parents=True, exist_ok=True)
    if a.report:
        res = {f.stem: np.load(f) for f in sorted(outdir.glob("*.npz")) if not f.name.startswith("ck_")}
        ref = res.get("base32")
        print(f"{'variante':10s} {'media':>8s} {'ondul. RMS':>11s} {'%':>6s} {'diff media vs base32':>21s}")
        for n, z in res.items():
            y = -z["im"]; sm = savgol_filter(y, 61, 3); r = np.sqrt(np.mean((y - sm) ** 2))
            d = np.mean(np.abs(y + ref["im"])) / np.mean(np.abs(ref["im"])) if ref is not None else np.nan
            print(f"{n:10s} {y.mean():8.4f} {r:11.2e} {100 * r / np.sqrt(np.mean(sm ** 2)):6.2f} {100 * d:20.2f}%")
        return 0
    env, nth = VARIANTS[a.variant]
    os.environ.update(env)
    ctx = sa.setup(a.run, a.it, a.base)
    pq, pw, pa = sa.shifted(ctx["table"], ctx["q_sel"], False)
    kf = float(np.sqrt(ctx["seeds"]["up"]["mass"] * ctx["seeds"]["up"]["mu_up"]))
    ks = np.asarray(ctx["s"]["ck_up_k_sparse"], float).ravel()
    row = np.array([ks[int(np.argmin(np.abs(ks - kf)))]])
    w = np.linspace(0.05, 0.6, 400)
    ck = outdir / f"ck_{a.variant}.tmp.npz"
    try:
        im = memory_safe_im_sigma(
            spin="up", cube=ctx["seeds"]["down"], pair_q=pq, pair_omega=pw, pair_a=pa, k_target=row,
            omega_target=w, physics=ctx["phys"], qff=ctx["q_sel"], sigma_nk=1, sigma_k_feature_fraction=0.0,
            n_theta=nth, omega_chunk=1000, workers=1, checkpoint=ck)[0]
    except ValueError:            # con una sola riga la ricostruzione in k (PCHIP) fallisce: la riga e' nel checkpoint
        c = np.load(ck)
        im = np.asarray(c["im_sparse"][0], float)
    for f in outdir.glob(f"ck_{a.variant}.tmp*"):
        f.unlink()
    np.savez_compressed(outdir / f"{a.variant}.npz", w=w, k=row, im=im)
    print(f"{a.variant}: fatto", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
