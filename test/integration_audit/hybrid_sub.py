#!/usr/bin/env python3
"""Bolla ibrida per provare la regola "sottrazione A0 solo ad alta Omega": ImPi della tabella SENZA sottrazione per
|Omega| < WC, quella CON sottrazione per |Omega| >= WC, sulle stesse righe Q e sugli stessi nodi Omega (i nodi della
tabella senza sottrazione devono stare tutti nella tabella con sottrazione, riga per riga alla stessa Q).  Poi
pair_gamma con gli argomenti di produzione (ricetta univoca + EXTRA, come rows_recipe.py).

Uso (dalla radice di SLIM):
    EXTRA="..." python3 test/integration_audit/hybrid_sub.py NOSUB_PAIRBUILD SUB_PAIRBUILD OUTDIR WC
(NOSUB_PAIRBUILD / SUB_PAIRBUILD = cartelle pairbuild con impi/impi_table.npz)."""
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "test"))
import run_test  # noqa: E402

nosub_dir, sub_dir, outdir, wc = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
a = dict(np.load(os.path.join(nosub_dir, "impi", "impi_table.npz"), allow_pickle=True))
b = np.load(os.path.join(sub_dir, "impi", "impi_table.npz"), allow_pickle=True)
wa, wb = np.round(a["omega"], 12), np.round(b["omega"], 12)
ib = np.searchsorted(wb, wa)
if np.any(ib >= wb.size) or not np.all(wb[np.clip(ib, 0, wb.size - 1)] == wa):
    sys.exit("i nodi Omega della tabella senza sottrazione non stanno tutti in quella con sottrazione")
fields = [f for f in ("ImPiFullDress", "ImPiFull", "ImPi") if f in a]
lo = np.abs(a["omega"]) < wc
for i, qv in enumerate(a["q"]):
    j = int(np.argmin(np.abs(b["q"] - qv)))
    if abs(b["q"][j] - qv) > 1e-9:
        print(f"riga Q = {qv:.6g}: nessuna riga uguale nella tabella con sottrazione, resta senza sottrazione")
        continue
    for f in fields:
        src = b[f] if f in b.files else b["ImPi"]
        a[f][i] = np.where(lo, a[f][i], src[j][ib])
os.makedirs(os.path.join(outdir, "impi"), exist_ok=True)
np.savez(os.path.join(outdir, "impi", "impi_table.npz"), **a)

ricetta = re.search(r'RICETTA="([^"]*)"', open(os.path.join(HERE, "test", "ricetta.sh")).read()).group(1)
args = run_test.build_parser().parse_args(ricetta.replace("\\\n", " ").split() + os.environ.get("EXTRA", "").split())
cfg = {k: getattr(args, k) for k in run_test.DEFAULTS}
pg = [sys.executable, "-m", "fflo.pair_gamma", "--no-plots", "--impi-table-path", os.path.join(outdir, "impi", "impi_table.npz"),
      "--kk-pad", "0", "--kk-oversample", "1", "--kk-tail", "zero", "--kk-tail-alpha", "nan", "--kk-max-n", "0",
      "--eta-gamma", "0.002", "--im-inv-sign-guard", cfg["im_sign_guard"], "--reference-mode", "proxy_residual",
      "--qp-residual-mode", "cross_inc", "--qpqp-source", "auto", "--qpqp-xi-cutoff", "0.015", "--qpqp-n-p", "5000",
      "--qpqp-n-phi", "24", "--residual-omega-taper-start", "0", "--residual-omega-taper-stop", f"{cfg['taper_stop']:g}",
      "--residual-omega-taper-mode", cfg["taper_mode"], "--out-dir", os.path.join(outdir, "pair")]
if cfg["ref_kk_fine_step"] > 0.0: pg += ["--ref-kk-fine-step", f"{cfg['ref_kk_fine_step']:.15g}"]
if cfg["taper_qfreeze"] > 0.0: pg += ["--residual-taper-qfreeze", f"{cfg['taper_qfreeze']:.15g}"]
if cfg["uv_guard_lambda"] > 0.0: pg += ["--residual-qmax-lambda", f"{cfg['uv_guard_lambda']:.15g}"]
if cfg["uv_complement"] > 0.0: pg += ["--uv-complement", f"{cfg['uv_complement']:.15g}"]
if cfg["ref_sigma0_shift"] > 0.0: pg += ["--ref-sigma0-shift", f"{cfg['ref_sigma0_shift']:.15g}"]
if cfg["taper_dressed_end"] > 0.0: pg += ["--taper-dressed-end", f"{cfg['taper_dressed_end']:.15g}"]
env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
rc = subprocess.run(pg, cwd=HERE, env=env, stdout=open(os.path.join(outdir, "pair_gamma.log"), "w"),
                    stderr=subprocess.STDOUT).returncode
print("pair_gamma rc", rc, "->", outdir)
