#!/usr/bin/env python3
"""Rilancia solo pair_gamma (argomenti di produzione: ricetta univoca + EXTRA + opzioni in coda) su una tabella ImPi gia'
fatta, per bisecare le opzioni che vivono solo in pair_gamma (taper, riferimento spostato da sigma0, complemento UV).
Env ETA_GAMMA (default 0.002 come run_test) per provare l'allargamento del riferimento libero.
Uso (dalla radice di SLIM): EXTRA="..." python3 test/integration_audit/pg_variant.py PAIRBUILD_DIR OUTDIR [opzioni run_test]"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "test"))
import run_test  # noqa: E402

src, outdir = sys.argv[1], sys.argv[2]
ricetta = re.search(r'RICETTA="([^"]*)"', open(os.path.join(HERE, "test", "ricetta.sh")).read()).group(1)
args = run_test.build_parser().parse_args(ricetta.replace("\\\n", " ").split() + os.environ.get("EXTRA", "").split()
                                          + sys.argv[3:])
cfg = {k: getattr(args, k) for k in run_test.DEFAULTS}
pg = [sys.executable, "-m", "fflo.pair_gamma", "--no-plots", "--impi-table-path", os.path.join(src, "impi", "impi_table.npz"),
      "--kk-pad", "0", "--kk-oversample", "1", "--kk-tail", "zero", "--kk-tail-alpha", "nan", "--kk-max-n", "0",
      "--eta-gamma", os.environ.get("ETA_GAMMA", "0.002"), "--im-inv-sign-guard", cfg["im_sign_guard"], "--reference-mode", "proxy_residual",
      "--qp-residual-mode", "cross_inc", "--qpqp-source", "auto", "--qpqp-xi-cutoff", "0.015", "--qpqp-n-p", "5000",
      "--qpqp-n-phi", "24", "--residual-omega-taper-start", "0", "--residual-omega-taper-stop", f"{cfg['taper_stop']:g}",
      "--residual-omega-taper-mode", cfg["taper_mode"], "--out-dir", os.path.join(outdir, "pair")]
if cfg["ref_kk_fine_step"] > 0.0: pg += ["--ref-kk-fine-step", f"{cfg['ref_kk_fine_step']:.15g}"]
if cfg["taper_qfreeze"] > 0.0: pg += ["--residual-taper-qfreeze", f"{cfg['taper_qfreeze']:.15g}"]
if cfg["uv_guard_lambda"] > 0.0: pg += ["--residual-qmax-lambda", f"{cfg['uv_guard_lambda']:.15g}"]
if cfg["uv_complement"] > 0.0: pg += ["--uv-complement", f"{cfg['uv_complement']:.15g}"]
if cfg["taper_sigma0"] > 0.0: pg += ["--taper-sigma0", f"{cfg['taper_sigma0']:.15g}"]
if cfg["ref_sigma0_shift"] > 0.0: pg += ["--ref-sigma0-shift", f"{cfg['ref_sigma0_shift']:.15g}"]
if cfg["taper_dressed_end"] > 0.0: pg += ["--taper-dressed-end", f"{cfg['taper_dressed_end']:.15g}"]
os.makedirs(outdir, exist_ok=True)
env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
rc = subprocess.run(pg, cwd=HERE, env=env, stdout=open(os.path.join(outdir, "pair_gamma.log"), "w"),
                    stderr=subprocess.STDOUT).returncode
print("pair_gamma rc", rc, "->", outdir, " (taper_dressed_end", cfg["taper_dressed_end"], " ref_sigma0_shift", cfg["ref_sigma0_shift"], ")")
