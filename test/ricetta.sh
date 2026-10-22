#!/bin/bash
# Ricetta unica della linea critica (2026-10-22).  L'unico posto dove stanno le opzioni di run_test.py: i lanciatori
# devono prenderle da qui (source test/ricetta.sh; ARGS="$(ricetta 0.85)").  Il perche' di ogni opzione, il test che la
# giustifica e il suo stato (fissa / a regola / APERTA) sono in doc/ricetta.md: chi cambia una riga qui aggiorna anche li'.
#
# Due parti:
#   RICETTA_FISSA   uguale per ogni P
#   ricetta_regola  dipende da P solo attraverso la profondita' del minoritario: la soglia del ramo |mu_up + sigma0_dn|
#                   deve stare almeno ~20 sotto l'inizio del taper (Lambda 6: ~57).  Misurato il 22 ott: margine 35 / 21 /
#                   10 a P = 0.75 / 0.80 / 0.85, quindi da 0.85 in su Lambda 10 con il taper alle soglie vestite.
# Solo bash (sul login di ophfe1 non c'e' python).  Niente virgole (sbatch --export taglia ARGS alla prima virgola).

RICETTA_FISSA="--alpha 0.4 --delta 1e-06 --thouless-q-mode disk-max --q-pin-cluster 0.006 \
--k-update-max 8 --high-k-sigma pair-contact --contact-tail --high-k-internal-sigma0 --high-k-dress translate \
--pintmax 12 --core-n 64 --sigma-nk 18 --sigma-k-kf-offsets 0.01:0.03:0.1:0.3:0.6 --sigma-omega-dense-w 0.06 \
--sigma-omega-ir 0.001 --sigma-cell-window --sigma-omega-union --sigma-ring-eps-core 0.002 \
--cube-eta 1e-05 --w-base-ir 1e-06 --pole-all-roots --pair-pole-deposit \
--p-nodes 181 --p-feature-width 0.08 --p-feature-nodes 32 --p-feature-mode kf_only --impi-p-graded-min 1e-06 \
--lattice-dw 0.00025 --lattice-n-linear 160 --lattice-n-tail 400 --lattice-ir 1e-06 --impi-eps-union 0.12 \
--angular-feature-nodes 21 --phi-energy-step 0.125 --omega-per-row --partner-table --skip-guard-rows \
--control-analytic --qp-control-rmax 1 --qp-e-interp-k2 --qp-z-local --qp-branch-track --qp-gamma-floor 1e-05 \
--coherent-angle-mode phipanel --coherent-nk 192 --coherent-phi-panels 12 --coherent-phi-feature-n 12 \
--coherent-graded-min 1e-06 --coherent-k-graded-n 40 \
--taper-mode qcut_cosine --taper-stop 10 --taper-qfreeze 1 --ref-sigma0-shift 1 --uv-complement 1 --uv-guard-lambda 2 \
--ref-kk-fine-step 0.00025 --eta-floor exact_zero \
--density-eta-tail-subtract --density-tail-model --bubble-bound-stop 3 --prune-keep 2"

# opzioni a regola: P <= 0.80 -> Lambda 6; P >= 0.85 -> Lambda 10, taper alle soglie vestite, tabella e Sigma piu' larghe
ricetta_regola() {
  if awk -v p="$1" 'BEGIN { exit !(p >= 0.845) }'; then
    echo "--bubble-lambda 10 --taper-dressed-end 80 --omega-tail-max 420 --sigma-nomega 289 --w-update-max 400"
  else
    echo "--bubble-lambda 6 --sigma-nomega 193"
  fi
}

ricetta() {
  [ -n "${1:-}" ] || { echo "uso: ricetta P" >&2; return 1; }
  echo "$RICETTA_FISSA $(ricetta_regola "$1")"
}
