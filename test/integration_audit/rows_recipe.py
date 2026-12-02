#!/usr/bin/env python3
"""Bolla + pair_gamma di produzione (ricetta univoca, stesso comando e ambiente di test/run_test.py) su poche righe Q.

Per isolare un difetto d'integrazione riga per riga contro la Thouless esatta (test/static_gamma.py) cambiando un
fattore alla volta.  La produzione e' solo letta.

Uso (dalla radice di SLIM):
    python3 test/integration_audit/rows_recipe.py CUBEDIR OUTDIR QFRACS WORKERS [opzioni di run_test ...] [-- opzioni pairbuild]
    CUBEDIR  cartella next_cubes (le cube d'ingresso della tabella da rifare)
    QFRACS   righe in unita' di qff, separate da ':'
    opzioni di run_test: sovrascrivono la ricetta (es. --p-nodes 362 --qp-gamma-floor 1e-6)
    dopo '--': argomenti passati tali e quali a fflo.pairbuild
Env: EXTRA (stringa di opzioni run_test aggiunte dopo la ricetta, come nei lanciatori); il resto dell'ambiente passa.
"""
import glob
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, "test"))
import run_test  # noqa: E402

cubedir, outdir, qfr, workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rest = sys.argv[5:]
pb_extra = rest[rest.index("--") + 1:] if "--" in rest else []
over = rest[:rest.index("--")] if "--" in rest else rest
ricetta = re.search(r'RICETTA="([^"]*)"', open(os.path.join(HERE, "test", "ricetta.sh")).read()).group(1)
argv = ricetta.replace("\\\n", " ").split() + os.environ.get("EXTRA", "").split() + over
args = run_test.build_parser().parse_args(argv)
cfg = {k: getattr(args, k) for k in run_test.DEFAULTS}

up = glob.glob(os.path.join(cubedir, "A_komega_spinup_*.npz"))[0]
down = glob.glob(os.path.join(cubedir, "A_komega_spindown_*.npz"))[0]
zu, zd = np.load(up), np.load(down)
mu_up = float(np.asarray(zu["mu_up"]).reshape(-1)[0])
mu_dn = float(np.asarray(zd["mu_dn" if "mu_dn" in zd.files else "mu_down"]).reshape(-1)[0])
qff = float(np.sqrt(mu_up) - np.sqrt(mu_dn))
q_table_max = min(cfg["q_cap"], float(np.asarray(zu["k"]).reshape(-1)[-1]) - cfg["bubble_lambda"] - 0.1)
q_grid = [float(f) * qff for f in qfr.split(":")]

# ---- ambiente: come run_test.py (righe 619-660)
env = dict(os.environ)
env["SIGMA_PN_PINTMAX"] = f"{cfg['pintmax']:g}"
env["SIGMA_PN_RING_MODE"] = cfg["ring_mode"]
env["SIGMA_PN_ANGLE_EXACT_CUT"] = str(cfg["angle_exact_cut"])
env["SIGMA_PN_Q_GL_N"] = str(cfg["q_gl_n"])
if cfg["omega_pauli_step"] > 0: env["OMEGA_PAULI_STEP"] = f"{cfg['omega_pauli_step']:g}"
if cfg["omega_dressed_step"] > 0: env["OMEGA_DRESSED_STEP"] = f"{cfg['omega_dressed_step']:g}"
if cfg["impi_p_graded_min"] > 0: env["IMPI_P_GRADED_MIN"] = f"{cfg['impi_p_graded_min']:g}"
if cfg["coherent_graded_min"] > 0:
    env["COHERENT_K_GRADED_MIN"] = env["COHERENT_PHI_GRADED_MIN"] = f"{cfg['coherent_graded_min']:g}"
if cfg["qp_e_interp_k2"]: env["QP_E_INTERP_K2"] = "1"
if cfg["qp_control_rmax"] > 0.0: env["QP_CONTROL_RMAX"] = f"{cfg['qp_control_rmax']:g}"
if cfg["qp_z_local"]: env["QP_Z_LOCAL"] = "1"
if cfg["phi_energy_step"] > 0.0:
    env["COHERENT_PHI_ENERGY_STEP"] = env["IMPI_PHI_ENERGY_STEP"] = f"{cfg['phi_energy_step']:g}"
if cfg["partner_table"]: env["IMPI_PARTNER_TABLE"] = "1"
if cfg["qp_branch_track"]: env["QP_BRANCH_TRACK"] = "1"
if cfg["impi_no_sub"]: env["IMPI_NO_SUB"] = "1"
if cfg["impi_sub_omega_min"] > 0.0: env["IMPI_SUB_OMEGA_MIN"] = f"{cfg['impi_sub_omega_min']:g}"
if cfg["coherent_k_graded_n"] > 0: env["COHERENT_K_GRADED_N"] = str(cfg["coherent_k_graded_n"])
env["COHERENT_PHI_PANELS"] = str(cfg["coherent_phi_panels"])
env["COHERENT_PHI_FEATURE_N"] = str(cfg["coherent_phi_feature_n"])
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[v] = "1"

# ---- pairbuild: come run_test.py (righe 727-815)
fhw = cfg["omega_feature_half_width"] if cfg["omega_feature_half_width"] >= 0.0 else abs(mu_up - mu_dn) + 0.05
fn = cfg["omega_feature_nodes"] if cfg["omega_feature_nodes"] > 0 else (21 if cfg["profile"] == "turbo" else 81)
cmd = [sys.executable, "-m", "fflo.pairbuild", "--up", up, "--down", down, "--out-dir", outdir,
       "--workers", str(workers), "--profile", cfg["profile"],
       "--q-points", ",".join(f"{v:.15g}" for v in q_grid), "--q-table-max", f"{q_table_max:.15g}",
       "--omega-feature-mode", cfg["omega_mode"], "--omega-feature-half-width", f"{fhw:.15g}",
       "--omega-feature-nodes", str(fn)]
if cfg["lattice_n_tail"] > 0: cmd += ["--lattice-n-tail", str(cfg["lattice_n_tail"])]
if cfg["lattice_ir"] > 0.0:
    cmd += ["--lattice-ir", f"{cfg['lattice_ir']:.15g}", "--lattice-ir-ppd", f"{cfg['lattice_ir_ppd']:.15g}"]
if cfg["omega_tail_max"] > 0.0: cmd += ["--omega-tail-max", f"{cfg['omega_tail_max']:.15g}"]
if cfg["eps_lattice_n_tail"] > 0: cmd += ["--eps-lattice-n-tail", str(cfg["eps_lattice_n_tail"])]
if cfg["lattice_n_linear"] > 0: cmd += ["--lattice-n-linear", str(cfg["lattice_n_linear"])]
if cfg["angular_feature_nodes"] >= 0: cmd += ["--angular-feature-nodes", str(cfg["angular_feature_nodes"])]
if cfg["p_feature_width"] >= 0: cmd += ["--p-feature-width", f"{cfg['p_feature_width']:.15g}"]
if cfg["p_feature_nodes"] >= 0: cmd += ["--p-feature-nodes", str(cfg["p_feature_nodes"])]
if cfg["p_feature_mode"]: cmd += ["--p-feature-mode", cfg["p_feature_mode"]]
if cfg["impi_eps_union"] > 0:
    cmd += ["--eps-union-core", f"{cfg['impi_eps_union']:.15g}"]
    if cfg["impi_eps_window"] and cfg["control_analytic"]: cmd += ["--eps-window-only"]
elif cfg["impi_eps_window"]:
    cmd += ["--eps-window-only"]
if abs(cfg["lattice_dw"] - 1.0e-3) > 1e-12: cmd += ["--lattice-dw", f"{cfg['lattice_dw']:.15g}"]
if cfg["omega_feature_q_min"] >= 0.0: cmd += ["--omega-feature-q-min", f"{cfg['omega_feature_q_min']:.15g}"]
if cfg["omega_feature_q_max"] >= 0.0: cmd += ["--omega-feature-q-max", f"{cfg['omega_feature_q_max']:.15g}"]
if cfg["omega_feature_q_max_points"] > 0: cmd += ["--omega-feature-q-max-points", str(cfg["omega_feature_q_max_points"])]
if cfg["bubble_lambda"] != 4.0: cmd += ["--bubble-p-int-max", f"{cfg['bubble_lambda']:.15g}"]
if cfg["p_nodes"] > 0: cmd += ["--p-nodes", str(cfg["p_nodes"])]
if cfg["coherent_nk"] > 0: cmd += ["--coherent-nk", str(cfg["coherent_nk"])]
if cfg["coherent_angle_mode"] != "kjac": cmd += ["--coherent-angle-mode", cfg["coherent_angle_mode"]]
if cfg["ref_kk_fine_step"] > 0.0: cmd += ["--ref-kk-fine-step", f"{cfg['ref_kk_fine_step']:.15g}"]
if cfg["taper_qfreeze"] > 0.0: cmd += ["--residual-taper-qfreeze", f"{cfg['taper_qfreeze']:.15g}"]
if cfg["uv_guard_lambda"] > 0.0: cmd += ["--residual-qmax-lambda", f"{cfg['uv_guard_lambda']:.15g}"]
if cfg["uv_complement"] > 0.0: cmd += ["--uv-complement", f"{cfg['uv_complement']:.15g}"]
if cfg["omega_per_row"]: cmd += ["--omega-per-row"]
if cfg["skip_guard_rows"]: cmd += ["--skip-guard-rows"]
if cfg["taper_sigma0"] > 0.0: cmd += ["--taper-sigma0", f"{cfg['taper_sigma0']:.15g}"]
if cfg["ref_sigma0_shift"] > 0.0: cmd += ["--ref-sigma0-shift", f"{cfg['ref_sigma0_shift']:.15g}"]
if cfg["taper_dressed_end"] > 0.0: cmd += ["--taper-dressed-end", f"{cfg['taper_dressed_end']:.15g}"]
if cfg["control_analytic"]: cmd += ["--control-analytic"]
if cfg["qp_gamma_floor"] > 0.0: cmd += ["--qp-gamma-floor", f"{cfg['qp_gamma_floor']:.15g}"]
cmd += ["--skip-pair"] + pb_extra

# ---- pair_gamma: come run_test.py (righe 838-866)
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
if cfg["taper_sigma0"] > 0.0: pg += ["--taper-sigma0", f"{cfg['taper_sigma0']:.15g}"]
if cfg["ref_sigma0_shift"] > 0.0: pg += ["--ref-sigma0-shift", f"{cfg['ref_sigma0_shift']:.15g}"]
if cfg["taper_dressed_end"] > 0.0: pg += ["--taper-dressed-end", f"{cfg['taper_dressed_end']:.15g}"]

os.makedirs(outdir, exist_ok=True)
print(" ".join(cmd[2:]), flush=True)
rc = subprocess.run(cmd, env=env, cwd=HERE).returncode
print("pairbuild rc", rc, flush=True)
if rc == 0:
    rc = subprocess.run(pg, env=env, cwd=HERE, stdout=open(os.path.join(outdir, "pair_gamma.log"), "w"),
                        stderr=subprocess.STDOUT).returncode
    print("pair_gamma rc", rc, flush=True)
sys.exit(rc)
