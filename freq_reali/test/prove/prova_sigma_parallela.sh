#!/bin/bash
# Prova (17 nov 2026, freq_reali): un passo ridotto del ciclo a P = 0.30 (12 righe Q, residuo della bolla gia' calcolato in
# out/probe030_a), due volte: Sigma_up e Sigma_down una dopo l'altra (seq) e insieme (par, --sigma-spins-parallel).
# Controlla che le righe di Sigma siano identiche, misura i tempi, e controlla la parte analitica ristretta a |Omega| >= 30
# contro quella di probe030_a (calcolata su tutti i nodi e poi azzerata).
# Uso (da freq_reali): bash test/prove/prova_sigma_parallela.sh
set -euo pipefail
source test/ricetta.sh
Q=$(python3 -c "import json; print(json.load(open('out/probe030_a/config.json'))['q_probe'])")
C=../out/cluster/P0p30_d1e6x/iter007/next_cubes
for v in seq par; do
  o=out/probe030_s_$v; rm -rf $o; mkdir -p $o/iter001/pairbuild/impi
  cp out/probe030_a/iter001/pairbuild/impi/impi_residual_grid.npz $o/iter001/pairbuild/impi/
  extra=""; [ $v = par ] && extra="--sigma-spins-parallel"
  t0=$(date +%s)
  python3 test/run_test.py $(ricetta_linea 0.30) --out $o --up $C/A_komega_spinup_iter007.npz --down $C/A_komega_spindown_iter007.npz \
    --workers 10 --iters 1 --q-probe "$Q" --sigma-nk 2 --sigma-nomega 40 $extra > test/logs/probe030_s_$v.log 2>&1
  echo "$v: $(( $(date +%s) - t0 )) s in tutto"
done
python3 - <<'PY'
import numpy as np, os, time
for sp in ("up", "down"):
    a = np.load(f"out/probe030_s_seq/iter001/density/imsigma_{sp}_checkpoint.npz")
    b = np.load(f"out/probe030_s_par/iter001/density/imsigma_{sp}_checkpoint.npz")
    print(f"Sigma_{sp}: righe {a['im_sparse'].shape}, identiche: {np.array_equal(a['im_sparse'], b['im_sparse'])}, "
          f"scarto massimo {np.nanmax(np.abs(a['im_sparse'] - b['im_sparse'])):.1e}")
for v in ("seq", "par"):
    d = f"out/probe030_s_{v}/iter001"
    t_pair = os.path.getmtime(f"{d}/pairbuild/pair/pair_gamma_table.npz")
    t_up = os.path.getmtime(f"{d}/density/imsigma_up_checkpoint.npz")
    t_dn = os.path.getmtime(f"{d}/density/imsigma_down_checkpoint.npz")
    t_end = os.path.getmtime(f"{d}/density/density_results.npz")
    print(f"{v}: Sigma finita {max(t_up, t_dn) - t_pair:.0f} s dopo la tabella, densita' finita {t_end - t_pair:.0f} s dopo")
x = np.load("out/probe030_a/iter001/pairbuild/impi/impi_table.npz")["ImPiQPQP"]
y = np.load("out/probe030_s_seq/iter001/pairbuild/impi/impi_table.npz")["ImPiQPQP"]
print(f"parte analitica (ristretta contro tutta): identica {np.array_equal(x, y)}, scarto massimo {np.max(np.abs(x - y)):.1e}")
PY
