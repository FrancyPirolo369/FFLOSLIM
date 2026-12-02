#!/bin/bash
#SBATCH --job-name=fflo_slim
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --account=try26_pirolo
#SBATCH --partition=dcgp_usr_prod
#SBATCH --qos=normal
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=200G
# Leonardo CINECA (DCGP, 112 core / 512 GB per nodo) -- 2026-10-21.  Stesso contratto di run.slurm (ophfe1):
#   TAG     nome della run, output in out/$TAG
#   TARGET  iterazioni totali volute
#   ARGS    manopole di test/run_test.py
# Ambiente: module python/3.11.7 + venv in /leonardo_work/try26_pirolo/venvs/fflo (numpy, scipy), creato una volta dal login.
# Walltime 8 h, --time-budget 450 min: run_test non inizia un'iterazione che non finirebbe; se mancano
# iterazioni il job si risottomette con gli stessi core.  Fatturazione: ore x max(CPU/112, mem/512 GB) x 112.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.11.7
source "${FFLO_VENV:-/leonardo_work/try26_pirolo/venvs/fflo}/bin/activate"
set -u          # dopo module/venv: i loro script possono usare variabili non definite
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$SLURM_JOB_ID"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

: "${TAG:?serve TAG}" "${TARGET:?serve TARGET}"
ARGS="${ARGS:-}"
echo "== TAG=$TAG TARGET=$TARGET cpu=$SLURM_CPUS_PER_TASK ARGS=$ARGS =="

# shellcheck disable=SC2086  # ARGS va spezzato in parole di proposito
python3 test/run_test.py --out "out/$TAG" --target "$TARGET" --iters 1000 \
    --workers "$SLURM_CPUS_PER_TASK" --time-budget "${TIME_BUDGET:-450}" $ARGS

DONE=$(python3 -c "import sys; sys.path.insert(0, 'test'); import run_test; print(run_test.last_complete_iteration('out/$TAG')[0])")
echo "== $TAG: $DONE / $TARGET iterazioni complete =="
if [ "${AUTOCHAIN:-1}" = "1" ] && [ "$DONE" -lt "$TARGET" ]; then
  echo "== $TAG: richiedo la continuazione =="
  cd "$SLURM_SUBMIT_DIR"
  sbatch --cpus-per-task="$SLURM_CPUS_PER_TASK" --export=ALL,TAG="$TAG",TARGET="$TARGET",ARGS="$ARGS" \
         --job-name="slim_$TAG" run_leonardo.slurm
fi
