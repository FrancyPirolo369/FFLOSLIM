#!/bin/bash
# RS (2026-10-19): alta P ripartita dagli stati finali delle run t con --ref-sigma0-shift 1.
#
# Negli stati profondi (|sigma0_dn| > 2 Lambda^2 - 5 - mu_up - mu_dn ~ 65) il taper qcut, tarato sulle energie
# NUDE, butta il gradino +1/8 del residuo fra la soglia nuda e quella vestita (~|sigma0|): g_c sottostimato
# (0.97t it30: 1.692 contro esatto statico 2.149) e un continuo di coppia nudo spurio in [65, |sigma0|] che
# entra in Sigma.  Con il riferimento spostato da sigma0 (vuoto) la parte tagliata torna con KK analitica:
# offline 2.145, forma del disco entro 0.2 delta dall'esatto (out/report_20261019/figs/refshift_P0p97t_it30.png).
# Dove |sigma0_dn| < ~65 l'opzione non cambia nulla (0.75-0.85 t, tutte le m).
#
# Ricetta = quella della P0p97_d1e4t (config.json) + --ref-sigma0-shift 1.  Seme = ultima iterazione completa
# della run sorgente, copiata in ../seeds_warm/$tag (stesso P: niente regrid).  Solo bash: niente python sul login.
#
# Uso (da test/):   ./submit_highP_rs.sh            (DRY di default: stampa e basta)
#                   DRY=0 ./submit_highP_rs.sh
# Variabili:        SOURCES="P0p97_d1e4t P0p98_d1e4t"   TARGET=15   CPUS=56   ALPHA=0.5   SUFFIX=rs
#                   DELTA=1e-5 SOURCES="P0p97_rs" SUFFIX=rs5: riparte dall'ultima iterazione di una rs con altro delta
#                   RECIPE="...": ricetta intera al posto di quella della 0.97t (ALPHA/DELTA ignorati), es. d1e6x
#                   EXTRA="--cube-eta 1e-4 ...": manopole aggiunte alla ricetta (es. griglie IR)
#                   SLURM_SCRIPT=run_leonardo.slurm: per Leonardo CINECA (default run.slurm, ophfe1)
#                   SBATCH_EXTRA="--exclusive": opzioni sbatch in piu' (senza virgole), passate anche alle continuazioni
#                   CONTINUE=1: allunga le run gia' esistenti fino a TARGET (riprendono dall'ultima iterazione
#                   completa; il seme in ../seeds_warm/$tag serve solo alla it1 e non viene ricopiato)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs ../seeds_warm

DRY="${DRY:-1}"
CONTINUE="${CONTINUE:-0}"
TARGET="${TARGET:-15}"
CPUS="${CPUS:-56}"
ALPHA="${ALPHA:-0.5}"
DELTA="${DELTA:-0.0001}"
EXTRA="${EXTRA:-}"          # manopole in piu' (senza virgole), aggiunte in fondo alla ricetta
SUFFIX="${SUFFIX:-rs}"
SOURCES="${SOURCES:-P0p75_d1e4t P0p80_d1e4t P0p85_d1e4t P0p90_d1e4t P0p95_d1e4t P0p97_d1e4t P0p98_d1e4t}"
ARGS_BASE="--alpha $ALPHA --delta $DELTA --pintmax 12.0 --bubble-lambda 6.0 --taper-mode qcut_cosine --taper-stop 10.0 --p-nodes 181 --coherent-nk 192 --k-update-max 8.0 --core-n 64 --sigma-nk 18 --sigma-nomega 193 --impi-eps-union 0.12 --lattice-dw 0.00025 --angular-feature-nodes 21 --p-feature-width 0.08 --p-feature-nodes 32 --p-feature-mode kf_only --sigma-omega-dense-w 0.06 --sigma-k-kf-offsets 0.01:0.03:0.1:0.3:0.6 --lattice-n-linear 160 --lattice-n-tail 400 --thouless-q-mode disk-max --eta-floor exact_zero --high-k-sigma pair-contact --prune-keep 2 --impi-p-graded-min 0.0001 --coherent-angle-mode phipanel --coherent-graded-min 0.0001 --coherent-k-graded-n 40 --coherent-phi-panels 12 --control-analytic --qp-control-rmax 1.0 --qp-e-interp-k2 --uv-guard-lambda 2.0 --uv-complement 1.0 --omega-per-row --skip-guard-rows --taper-qfreeze 1.0 --ref-kk-fine-step 0.00025 --coherent-phi-feature-n 12 --contact-tail --high-k-internal-sigma0 --sigma-cell-window --sigma-omega-union --sigma-ring-eps-core 0.002 --phi-energy-step 0.5 --partner-table --qp-z-local --qp-gamma-floor 1e-07 --qp-branch-track --density-eta-tail-subtract --density-tail-model --ref-sigma0-shift 1"
if [ -n "${RECIPE:-}" ]; then ARGS_BASE="$RECIPE"; fi

for src in $SOURCES; do
  tag="${src%%_*}_${SUFFIX}"
  if [ -d "../out/$tag" ] && [ "$CONTINUE" != 1 ]; then
    echo "  $tag: out/$tag esiste gia', salto (la sua catena riprende da sola; CONTINUE=1 per allungarla)"
    continue
  fi
  # un job con lo stesso nome gia' in coda (out/$tag nasce solo quando il job parte: 2026-10-19, doppio lancio)
  if squeue -u "$USER" -h -o "%j" 2>/dev/null | grep -qx "slim_$tag"; then
    echo "  $tag: job slim_$tag gia' in coda, salto"
    continue
  fi
  if [ "$CONTINUE" = 1 ]; then
    if [ ! -d "../out/$tag" ] || [ ! -s "../seeds_warm/$tag/A_komega_spinup_reseed.npz" ]; then
      echo "  $tag: niente da allungare (manca out/$tag o il seme), salto"
      continue
    fi
    args="$ARGS_BASE $EXTRA --up seeds_warm/$tag/A_komega_spinup_reseed.npz --down seeds_warm/$tag/A_komega_spindown_reseed.npz"
    cmd=(sbatch --cpus-per-task="$CPUS" ${SBATCH_EXTRA:-} --export=ALL,TAG="$tag",TARGET="$TARGET",ARGS="$args" --job-name="slim_$tag" "${SLURM_SCRIPT:-run.slurm}")
    if [ "$DRY" = 1 ]; then
      echo "  DRY: allungo $tag fino a TARGET $TARGET ($(ls -d ../out/"$tag"/iter* 2>/dev/null | wc -l) cartelle iter), $CPUS cpu"
    else
      env -u LADDER -u LADDER_ARGS -u LADDER_SUFFIX "${cmd[@]}"
      echo "  $tag: allungata fino a TARGET $TARGET"
    fi
    continue
  fi
  # ultima iterazione con entrambe le cube non vuote
  up="" down="" it=""
  for nc in $(ls -d ../out/"$src"/iter*/next_cubes 2>/dev/null | sort -r); do
    u=$(ls "$nc"/A_komega_spinup_iter*.npz 2>/dev/null | head -1 || true)
    d=$(ls "$nc"/A_komega_spindown_iter*.npz 2>/dev/null | head -1 || true)
    if [ -n "$u" ] && [ -n "$d" ] && [ -s "$u" ] && [ -s "$d" ]; then
      up="$u"; down="$d"; it=$(basename "$(dirname "$nc")"); break
    fi
  done
  if [ -z "$up" ]; then
    echo "  $tag: nessuna cuba completa in ../out/$src, salto"
    continue
  fi
  seed="../seeds_warm/$tag"
  args="$ARGS_BASE $EXTRA --up ${seed#../}/A_komega_spinup_reseed.npz --down ${seed#../}/A_komega_spindown_reseed.npz"
  case "$args" in
    *,*) echo "ERRORE: virgola in ARGS ($args): sbatch --export la usa come separatore e taglia il resto"; exit 1 ;;
  esac
  cmd=(sbatch --cpus-per-task="$CPUS" ${SBATCH_EXTRA:-} --export=ALL,TAG="$tag",TARGET="$TARGET",ARGS="$args" --job-name="slim_$tag" "${SLURM_SCRIPT:-run.slurm}")
  if [ "$DRY" = 1 ]; then
    echo "  DRY: $tag da $src $it ($(basename "$up"), $(basename "$down")), $CPUS cpu, TARGET $TARGET"
    continue
  fi
  mkdir -p "$seed"
  cp "$up" "$seed/A_komega_spinup_reseed.npz"
  cp "$down" "$seed/A_komega_spindown_reseed.npz"
  env -u LADDER -u LADDER_ARGS -u LADDER_SUFFIX "${cmd[@]}"
  echo "  $tag: da $src $it, $CPUS cpu, TARGET $TARGET"
done
echo "ricetta: $ARGS_BASE"
