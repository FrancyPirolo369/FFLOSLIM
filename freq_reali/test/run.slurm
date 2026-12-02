#!/bin/bash
#SBATCH --job-name=fflo_slim
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=120G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# Un loop test/run_test.py con ripresa (sottomettere da test/).  Variabili (da submit.sh):
#   TAG     nome della run, output in out/$TAG
#   TARGET  iterazioni totali volute
#   ARGS    manopole di test/run_test.py (tutto il resto e' il default di CONFIG)
# run_test riprende da solo dall'ultima iterazione completa; --time-budget gli
# impedisce di iniziare un'iterazione che non finirebbe nel walltime.  Se alla
# fine mancano iterazioni e il job non e' fallito, si risottomette.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

: "${TAG:?serve TAG}" "${TARGET:?serve TARGET}"
ARGS="${ARGS:-}"
echo "== TAG=$TAG TARGET=$TARGET cpu=$SLURM_CPUS_PER_TASK ARGS=$ARGS =="

# shellcheck disable=SC2086  # ARGS va spezzato in parole di proposito
# 18 nov (freq_reali): seme da preparare dentro il job (sul login non c'e' python): RESEED_UP/RESEED_DN portati a RESEED_P
# (test/reseed_regrid.py) e rivestiti alle righe alte (test/veste_seme.py), solo la prima volta (la catena li ritrova)
if [ -n "${RESEED_P:-}" ] && [ ! -s "seeds_warm/$TAG/A_komega_spinup_reseed.npz" ]; then
  python3 test/reseed_regrid.py --up "$RESEED_UP" --down "$RESEED_DN" --P "$RESEED_P" --out-dir "seeds_warm/$TAG"
  python3 test/veste_seme.py "seeds_warm/$TAG"
fi
RC=0
python3 test/run_test.py --out "out/$TAG" --target "$TARGET" --iters 1000 \
    --workers "$SLURM_CPUS_PER_TASK" --time-budget 215 $ARGS || RC=$?
# 18 nov (freq_reali): codice 3 = a g fisso la distanza dalla criticita' e' scesa sotto --min-distance: niente catena ne' scaletta
if [ "$RC" = 3 ]; then echo "== $TAG: SOPRACRITICO o troppo vicino alla linea (out/$TAG/SOPRACRITICO): fermo tutto =="; exit 0; fi
if [ "$RC" != 0 ]; then exit "$RC"; fi

DONE=$(python3 -c "import sys; sys.path.insert(0, 'test'); import run_test; print(run_test.last_complete_iteration('out/$TAG')[0])")
echo "== $TAG: $DONE / $TARGET iterazioni complete =="
# 18 nov (freq_reali): con --stop-tol la run si ferma da sola a convergenza (out/$TAG/CONVERGED): conta come finita
if [ -f "out/$TAG/CONVERGED" ]; then echo "== $TAG: convergenza ($(cat out/$TAG/CONVERGED)) =="; DONE="$TARGET"; fi
if [ "${AUTOCHAIN:-1}" = "1" ] && [ "$DONE" -lt "$TARGET" ]; then
  echo "== $TAG: richiedo la continuazione =="
  cd "$SLURM_SUBMIT_DIR"
  # stessi core del job corrente (senza, la catena tornava al default 28 di #SBATCH) (2026-10-19)
  # shellcheck disable=SC2086  # SBATCH_EXTRA (es. --exclusive, da submit_highP_rs.sh) va spezzato
  sbatch --cpus-per-task="$SLURM_CPUS_PER_TASK" ${SBATCH_EXTRA:-} --export=ALL,TAG="$TAG",TARGET="$TARGET",ARGS="$ARGS" \
         --job-name="slim_$TAG" run.slurm
fi

# Scaletta in P (target HI di submit.sh).  LADDER = P successivi ("0.80 0.90"),
# LADDER_ARGS = manopole senza --up/--down, LADDER_SUFFIX = suffisso dei tag.  Finito
# questo P, il successivo riparte dalla sua ultima iterazione con la griglia k rifatta
# sui kF nuovi (test/reseed_regrid.py).  Cancello: se all'ultima iterazione il gap di
# densita' del minoritario supera LADDER_MAXGAP (%, default 10) la scaletta si ferma.
if [ -n "${LADDER:-}" ] && [ "$DONE" -ge "$TARGET" ]; then
  GAP=$(grep -o "GAP: up=[^ ]* down=[^ ]*" "out/$TAG/loop.log" | tail -1 | sed 's/.*down=//; s/%//')
  if python3 -c "import sys; sys.exit(abs(float('$GAP')) > float('${LADDER_MAXGAP:-10}'))"; then
    read -r NEXT REST <<< "$LADDER"
    NTAG="P${NEXT/./p}_${LADDER_SUFFIX:-ladder}"
    read -r _ UP DN < <(python3 -c "import sys; sys.path.insert(0, 'test'); import run_test
last, paths = run_test.last_complete_iteration('out/$TAG'); print(last, *paths)")
    python3 test/reseed_regrid.py --up "$UP" --down "$DN" --P "$NEXT" --out-dir "seeds_warm/$NTAG"
    echo "== $TAG finito (gap down $GAP%): scaletta -> $NTAG, poi: ${REST:-fine} =="
    export LADDER="$REST"     # ALL lo porta al job nuovo (e alle sue continuazioni)
    cd "$SLURM_SUBMIT_DIR"
    sbatch --export=ALL,TAG="$NTAG",TARGET="$TARGET",ARGS="$LADDER_ARGS --up seeds_warm/$NTAG/A_komega_spinup_reseed.npz --down seeds_warm/$NTAG/A_komega_spindown_reseed.npz" \
           --job-name="slim_$NTAG" run.slurm
  else
    echo "== $TAG: gap down $GAP% oltre ${LADDER_MAXGAP:-10}%: scaletta FERMATA (restavano: $LADDER) =="
  fi
fi

# Scaletta AUTOMATICA a g fisso (18 nov 2026, freq_reali): LADDER_AUTO=1, LADDER_SUFFIX = suffisso comune dei tag,
# LADDER_ARGS = manopole senza --up/--down.  Finita (o a convergenza) questa P, test/scaletta_g.py sceglie la P successiva
# dalle distanze d gia' misurate (dimezza la distanza dalla P_c stimata) oppure dice FINE; il seme e' l'ultima iterazione
# di questa run portata alla P nuova (test/reseed_regrid.py) e rivestita alle righe alte (test/dress_seed.py: reseed_regrid
# le lascia nude, 2 nov).  Si ferma anche se il gap del minoritario supera LADDER_MAXGAP (%, default 10).
if [ "${LADDER_AUTO:-0}" = "1" ] && [ "$DONE" -ge "$TARGET" ]; then
  GAP=$(grep -o "GAP: up=[^ ]* down=[^ ]*" "out/$TAG/loop.log" | tail -1 | sed 's/.*down=//; s/%//')
  if ! python3 -c "import sys; sys.exit(abs(float('$GAP')) > float('${LADDER_MAXGAP:-10}'))"; then
    echo "== $TAG: gap down $GAP% oltre ${LADDER_MAXGAP:-10}%: scaletta FERMATA =="
    exit 0
  fi
  DEC=$(python3 test/scaletta_g.py "${LADDER_SUFFIX:?serve LADDER_SUFFIX}" | tee -a "out/scaletta_${LADDER_SUFFIX}.log" | tail -1)
  case "$DEC" in
    NEXT*) NEXT="${DEC#NEXT }" ;;
    *) echo "== scaletta ${LADDER_SUFFIX} finita: $DEC =="; exit 0 ;;
  esac
  NTAG="P${NEXT/./p}_${LADDER_SUFFIX}"
  # ricetta della P nuova (il ramo in Lambda dipende da P) + manopole fisse della spazzata; senza LADDER_EXTRA vale LADDER_ARGS
  if [ -n "${LADDER_EXTRA:-}" ]; then
    LADDER_ARGS="$(source test/ricetta.sh; ricetta_linea "$NEXT") $LADDER_EXTRA"
  fi
  read -r _ UP DN < <(python3 -c "import sys; sys.path.insert(0, 'test'); import run_test
last, paths = run_test.last_complete_iteration('out/$TAG'); print(last, *paths)")
  python3 test/reseed_regrid.py --up "$UP" --down "$DN" --P "$NEXT" --out-dir "seeds_warm/$NTAG"
  python3 test/veste_seme.py "seeds_warm/$NTAG"
  echo "== $TAG finito: scaletta -> $NTAG (P $NEXT) =="
  cd "$SLURM_SUBMIT_DIR"
  # shellcheck disable=SC2086
  sbatch --cpus-per-task="$SLURM_CPUS_PER_TASK" ${SBATCH_EXTRA:-} \
         --export=ALL,TAG="$NTAG",TARGET="$TARGET",ARGS="$LADDER_ARGS --up seeds_warm/$NTAG/A_komega_spinup_reseed.npz --down seeds_warm/$NTAG/A_komega_spindown_reseed.npz" \
         --job-name="slim_$NTAG" run.slurm
fi
