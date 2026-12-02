#!/bin/bash
# Convergenza 0.80/0.85 con le cure del 21 ottobre (ophfe1): ricetta d6m (delta 1e-6, Lambda 6, alpha 0.4)
# + nodi angolari in energia fini e pavimento A0 (--phi-energy-step 0.125 --qp-gamma-floor 1e-05, forma del disco = esatto)
# + righe oltre k=8 vestite (--high-k-dress translate) + poli molli di A_pair col peso esatto (--pair-pole-deposit)
# + rivelatore BUBBLE-BOUND che ferma solo una bolla rotta (soglia 3 = ImPi sotto -0.5).
# Stessa ricetta della v2L verificata su Leonardo a 0.80 (2 it pulite), piu' il deposito dei poli.
# Semi = ultima iterazione completa delle d6m.  Variabili: SOURCES, SUFFIX (default cv), TARGET (default 12), CPUS (56),
# ALPHA (default 0.4; 1 = passo pieno quando F = fresco - stato ha sempre lo stesso segno), SLURM_SCRIPT=run_leonardo.slurm
# per Leonardo (semi in ../out/<SOURCES>/iterNNN/next_cubes anche li'), SBATCH_EXTRA="--exclusive" su ophfe1.
# Uso, da test/:
#     bash launch_conv_ophfe1.sh           (prova a vuoto: stampa e basta)
#     DRY=0 bash launch_conv_ophfe1.sh     (lancia)
set -euo pipefail
cd "$(dirname "$0")"
REC="--alpha ${ALPHA:-0.4} --delta 1e-06 --pintmax 12 --bubble-lambda 6 --taper-mode qcut_cosine --taper-stop 10 --p-nodes 181 --coherent-nk 192 --k-update-max 8 --core-n 64 --sigma-nk 18 --sigma-nomega 193 --impi-eps-union 0.12 --lattice-dw 0.00025 --angular-feature-nodes 21 --p-feature-width 0.08 --p-feature-nodes 32 --p-feature-mode kf_only --sigma-omega-dense-w 0.06 --sigma-k-kf-offsets 0.01:0.03:0.1:0.3:0.6 --lattice-n-linear 160 --lattice-n-tail 400 --cube-eta 1e-05 --w-base-ir 1e-06 --sigma-omega-ir 0.001 --lattice-ir 1e-06 --q-pin-cluster 0.006 --thouless-q-mode disk-max --eta-floor exact_zero --high-k-sigma pair-contact --prune-keep 2 --impi-p-graded-min 1e-06 --coherent-angle-mode phipanel --coherent-graded-min 1e-06 --coherent-k-graded-n 40 --coherent-phi-panels 12 --control-analytic --qp-control-rmax 1 --qp-e-interp-k2 --uv-guard-lambda 2 --uv-complement 1 --ref-sigma0-shift 1 --pole-all-roots --omega-per-row --skip-guard-rows --taper-qfreeze 1 --ref-kk-fine-step 0.00025 --coherent-phi-feature-n 12 --contact-tail --high-k-internal-sigma0 --sigma-cell-window --sigma-omega-union --sigma-ring-eps-core 0.002 --partner-table --qp-z-local --qp-branch-track --density-eta-tail-subtract --density-tail-model --phi-energy-step 0.125 --qp-gamma-floor 1e-05 --high-k-dress translate --pair-pole-deposit --bubble-bound-stop 3"
RECIPE="$REC" SOURCES="${SOURCES:-P0p80_d6m P0p85_d6m}" SUFFIX="${SUFFIX:-cv}" TARGET="${TARGET:-12}" CPUS="${CPUS:-56}" \
  DRY="${DRY:-1}" ./submit_highP_rs.sh | grep -v "^ricetta:"
echo "seguire con:  STATUS_GLOB=\"out/P0p8*_${SUFFIX:-cv}/loop.log\" bash status.sh"
