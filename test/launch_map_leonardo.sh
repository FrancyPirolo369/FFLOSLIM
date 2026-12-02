#!/bin/bash
# Mappa del punto fisso ad alta P (2026-10-21): UNA iterazione dell'algoritmo corretto da stati con il minoritario
# legato in modo diverso (0.97: sigma0_dn -153 / -93 / -67; 0.98: -93 / -68), alpha 1 = risposta pura.
# In uscita (status.sh): g = Thouless dello stato, s0dn = sigma0_dn che l'algoritmo vuole all'iterazione dopo.
# Semi in ../out/P0p9*_m*/ (caricati da out/leonardo_seeds_dressed: ImS oltre 144 continuata col valore al bordo + righe k>8 vestite).
# TAGSUF (default x) = suffisso dei tag (P0p97_m153<TAGSUF>); BBSTOP = soglia di --bubble-bound-stop (default 0.5);
# SEEDS = elenco degli stati (default tutti e 5).  Uso, da test/:
#     bash launch_map_leonardo.sh           (prova a vuoto: stampa e basta)
#     DRY=0 bash launch_map_leonardo.sh     (lancia i job, 112 cpu, TARGET 1)
#     TAGSUF=z BBSTOP=3 SEEDS="P0p97_m153 P0p98_m93" DRY=0 bash launch_map_leonardo.sh   (solo alcuni stati)
#     CONTINUE=1 TARGET=8 TAGSUF=z BBSTOP=3 SEEDS="P0p97_m93" bash launch_map_leonardo.sh   (allunga run esistenti)
set -euo pipefail
cd "$(dirname "$0")"
REC="--alpha 1 --delta 1e-06 --pintmax 12 --bubble-lambda 10 --omega-tail-max 420 --taper-mode qcut_cosine --taper-stop 10 --taper-dressed-end 80 --p-nodes 181 --coherent-nk 192 --k-update-max 8 --core-n 64 --sigma-nk 18 --sigma-nomega 289 --w-update-max 400 --impi-eps-union 0.12 --lattice-dw 0.00025 --angular-feature-nodes 21 --p-feature-width 0.08 --p-feature-nodes 32 --p-feature-mode kf_only --sigma-omega-dense-w 0.06 --sigma-k-kf-offsets 0.01:0.03:0.1:0.3:0.6 --lattice-n-linear 160 --lattice-n-tail 400 --cube-eta 1e-05 --w-base-ir 1e-06 --sigma-omega-ir 0.001 --lattice-ir 1e-06 --q-pin-cluster 0.006 --thouless-q-mode disk-max --eta-floor exact_zero --high-k-sigma pair-contact --prune-keep 2 --impi-p-graded-min 1e-06 --coherent-angle-mode phipanel --coherent-graded-min 1e-06 --coherent-k-graded-n 40 --coherent-phi-panels 12 --control-analytic --qp-control-rmax 1 --qp-e-interp-k2 --uv-guard-lambda 2 --uv-complement 1 --ref-sigma0-shift 1 --pole-all-roots --omega-per-row --skip-guard-rows --taper-qfreeze 1 --ref-kk-fine-step 0.00025 --coherent-phi-feature-n 12 --contact-tail --high-k-internal-sigma0 --sigma-cell-window --sigma-omega-union --sigma-ring-eps-core 0.002 --partner-table --qp-z-local --qp-branch-track --density-eta-tail-subtract --density-tail-model --phi-energy-step 0.125 --qp-gamma-floor 1e-05 --high-k-dress translate --pair-pole-deposit --bubble-bound-stop ${BBSTOP:-0.5}"
for s in ${SEEDS:-P0p97_m153 P0p97_m93 P0p97_m67 P0p98_m93 P0p98_m68}; do
  RECIPE="$REC" SOURCES="$s" SUFFIX="${s#*_}${TAGSUF:-x}" TARGET="${TARGET:-1}" CPUS=112 SLURM_SCRIPT=run_leonardo.slurm DRY="${DRY:-1}" ./submit_highP_rs.sh | grep -v "^ricetta:"
done
echo "seguire con:  STATUS_GLOB=\"out/P0p9*_m*${TAGSUF:-x}/loop.log\" bash status.sh"
