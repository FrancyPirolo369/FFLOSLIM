#!/bin/bash
# Banco di Sigma a 4 stati (26 ott), validazione di --sigma-eps-ir: forza bruta (B, 3 core ciascuna, 2 alla volta) e
# motore spento/acceso (E, 2 core, 2 alla volta), le due code in parallelo: ~10 core.  Tetti di memoria per processo.
# Risultati in out/report_20261026/sigma_multi, lettura con compare.py.  Righe di jobs.txt:
#   B RUN IT SPIN K W1:..        E RUN IT SPIN K1:K2 W1:.. VARIANTE
cd /home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM
M=out/report_20261026/sigma_multi
grep '^B ' test/integration_audit/sigma_eps_ir/jobs.txt | xargs -P 2 -L 1 sh -c 'systemd-run --user --scope -q -p MemoryMax=1500M -p MemorySwapMax=0 python3 test/integration_audit/sigma_eps_ir/brute_sigma.py "$2" "$3" "$4" "$5" "$6" 3 > '$M'/log_B_$2_$4_$5.txt 2>&1; echo "B $2 $4 $5 rc=$?" >> '$M'/tempi.txt' _ &
grep '^E ' test/integration_audit/sigma_eps_ir/jobs.txt | xargs -P 2 -L 1 sh -c 'systemd-run --user --scope -q -p MemoryMax=2200M -p MemorySwapMax=0 python3 test/integration_audit/sigma_eps_ir/engine_sigma.py "$2" "$3" "$4" "$5" "$6" "$7" 2 > '$M'/log_E_$2_$4_$7.txt 2>&1; echo "E $2 $4 $7 rc=$?" >> '$M'/tempi.txt' _ &
wait
