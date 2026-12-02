#!/usr/bin/env python3
"""Rifa' SOLO il passo di densita' (Sigma, cube nuove, densita') di un'iterazione gia' fatta, con lo stesso comando e lo
stesso ambiente che test/run_test.py costruisce (righe 621-674 e 919-970), partendo dalla configurazione salvata della
run (config.json) e cambiando solo le chiavi date.  Serve a isolare quale opzione sposta la densita' (3 nov 2026:
eccesso di densita' del minoritario a P bassa con la ricetta finale contro d1e6x).
Ingressi: tabella di coppia di iterNNN e cube d'ingresso di quell'iterazione (next_cubes di iterNNN-1).
Uso (dalla radice di SLIM):
  python3 test/integration_audit/density_variant.py RUN_DIR IT OUT_DIR chiave=valore ...
  es. ... out/cluster/P0p40_L6tT 4 /tmp/v_base workers=4 sigma_nk=10 sigma_nomega=160
      ... out/cluster/P0p40_L6tT 4 /tmp/v_noir workers=4 sigma_nk=10 sigma_nomega=160 sigma_eps_ir=0
Valori: interi, reali, True/False, None o stringhe.  Env PAIR_TABLE: tabella di coppia al posto di quella della run.  Stampa le densita' mescolata e grezza (alpha 1)."""
import ast
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
run, it, outdir = sys.argv[1], int(sys.argv[2]), os.path.abspath(sys.argv[3])
cfg = json.load(open(os.path.join(run, "config.json")))
for kv in sys.argv[4:]:
    k, v = kv.split("=", 1)
    if k not in cfg:
        sys.exit(f"chiave sconosciuta: {k}")
    try:
        cfg[k] = ast.literal_eval(v)
    except (ValueError, SyntaxError):
        cfg[k] = v

pair_table = os.environ.get("PAIR_TABLE") or os.path.join(run, f"iter{it:03d}", "pairbuild", "pair", "pair_gamma_table.npz")
nc_in = os.path.join(run, f"iter{it - 1:03d}", "next_cubes")
up = glob.glob(os.path.join(nc_in, "A_komega_spinup_*.npz"))[0]
down = glob.glob(os.path.join(nc_in, "A_komega_spindown_*.npz"))[0]

import numpy as np  # noqa: E402

cube_k_max = float(np.asarray(np.load(up)["k"]).reshape(-1)[-1])
q_table_max = min(cfg["q_cap"], cube_k_max - cfg["bubble_lambda"] - 0.1)
k_update_max = cfg["k_update_max"] if cfg["k_update_max"] > 0 else q_table_max - cfg["pintmax"]

# ---- ambiente: come run_test.py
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
if cfg["sigma_cell_window"]: env["SIGMA_PN_CELL_WINDOW"] = "1"
if cfg["sigma_omega_union"]: env["SIGMA_PN_OMEGA_UNION"] = "1"
if cfg["sigma_ring_eps_core"] > 0.0: env["SIGMA_PN_RING_EPS_CORE"] = f"{cfg['sigma_ring_eps_core']:g}"
if cfg["impi_no_sub"]: env["IMPI_NO_SUB"] = "1"
if cfg.get("impi_sub_omega_min", 0.0) > 0.0: env["IMPI_SUB_OMEGA_MIN"] = f"{cfg['impi_sub_omega_min']:g}"
if cfg["sigma_eps_ir"] > 0.0:
    env["SIGMA_PN_EPS_IR"] = f"{cfg['sigma_eps_ir']:g}"
else:
    env.pop("SIGMA_PN_EPS_IR", None)
if cfg["coherent_k_graded_n"] > 0: env["COHERENT_K_GRADED_N"] = str(cfg["coherent_k_graded_n"])
env["COHERENT_PHI_PANELS"] = str(cfg["coherent_phi_panels"])
env["COHERENT_PHI_FEATURE_N"] = str(cfg["coherent_phi_feature_n"])
if cfg["pair_shift_fixed"] is not None: env["PAIR_SHIFT_FIXED"] = f"{cfg['pair_shift_fixed']:.15g}"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    env[v] = "1"

# ---- density: come run_test.py
dd, nc = os.path.join(outdir, "density"), os.path.join(outdir, "next_cubes")
os.makedirs(outdir, exist_ok=True)
cmd = [sys.executable, "-m", "fflo.density", "--pair-table", pair_table, "--seed-up", up, "--seed-down", down,
       "--subcritical-delta", f"{cfg['delta']:.15g}", "--sigma-nk", str(cfg["sigma_nk"]), "--n-theta", str(cfg["n_theta"]),
       "--omega-chunk", str(cfg["omega_chunk"]), "--sigma-nomega", str(cfg["sigma_nomega"]),
       "--eta-floor-mode", cfg["eta_floor"], "--thouless-q-mode", cfg["thouless_q_mode"],
       "--zero-fit-qmin", f"{cfg['zero_fit_qmin']:g}", "--zero-fit-qmax", f"{cfg['zero_fit_qmax']:g}",
       "--high-k-sigma-mode", cfg["high_k_sigma"], "--sigma-k-feature-fraction", "0", "--pole-refind-n-local", "61",
       "--k-update-max", f"{k_update_max:.15g}"]
if k_update_max > q_table_max - cfg["pintmax"] + 1e-12: cmd.append("--allow-partial-q-support")
if cfg["pole_all_roots"]: cmd.append("--pole-all-roots")
if cfg["high_k_dress"] != "none": cmd += ["--high-k-dress", cfg["high_k_dress"]]
if cfg["pair_pole_deposit"]: cmd.append("--pair-pole-deposit")
if cfg["sigma_tail_2d"]: cmd.append("--sigma-tail-2d")
if cfg["contact_tail"]: cmd.append("--density-contact-tail")
if cfg["high_k_internal_sigma0"]: cmd.append("--high-k-internal-sigma0")
if cfg["density_tail_model"]: cmd.append("--density-tail-model")
if cfg["density_eta_tail_subtract"]: cmd.append("--density-eta-tail-subtract")
if cfg["sigma0_mode"] != "fermi": cmd += ["--sigma0-mode-up", cfg["sigma0_mode"], "--sigma0-mode-down", cfg["sigma0_mode"]]
if cfg["density_fine_pole"]: cmd.append("--density-fine-pole")
elif cfg["density_pole_subtract"]: cmd.append("--density-pole-subtract")
if cfg["sigma_k_kf_offsets"]: cmd += ["--sigma-k-kf-offsets", cfg["sigma_k_kf_offsets"]]
if cfg["sigma_omega_dense_w"] > 0:
    cmd += ["--sigma-omega-dense-half-width", f"{cfg['sigma_omega_dense_w']:.15g}",
            "--sigma-omega-dense-stride", str(cfg["sigma_omega_dense_stride"])]
if cfg["sigma_omega_ir"] > 0.0: cmd += ["--sigma-omega-ir", f"{cfg['sigma_omega_ir']:.15g}"]
if cfg["w_update_min"] < 0.0: cmd += ["--w-update-min", f"{cfg['w_update_min']:.15g}"]
if cfg["w_update_max"] > 0.0: cmd += ["--w-update-max", f"{cfg['w_update_max']:.15g}"]
cmd += ["--mix", f"{cfg['alpha']:g}", "1.0", "--out-dir", dd, "--emit-cube-dir", nc,
        "--emit-cube-alpha", f"{cfg['alpha']:g}", "--iteration-index", str(it), "--workers", str(cfg["workers"])]
with open(os.path.join(outdir, "density.log"), "w") as fh:
    fh.write(" ".join(cmd) + "\n")
    fh.flush()
    rc = subprocess.run(cmd, env=env, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT).returncode
if rc:
    sys.exit(f"density rc={rc} (vedi {outdir}/density.log)")
txt = open(os.path.join(dd, "density_summary.txt")).read()
for case in (f"alpha_{cfg['alpha']:g}", "alpha_1"):
    m = re.search(rf"^{case} .*$", txt, re.M)
    if m:
        p = m.group(0).split()
        print(f"{case:9s} n_up {p[1]} ({p[3]})  n_dn {p[4]} ({p[6]})  P {p[8]}")
print("pin:", re.search(r"^pair_q_selected .*$", txt, re.M).group(0), "|", re.search(r"^pair_raw_thouless_shift .*$", txt, re.M).group(0))
