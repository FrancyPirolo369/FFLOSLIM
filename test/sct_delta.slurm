#!/bin/bash
#SBATCH --job-name=sct_delta
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=80G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# Assunzione comune da provare: delta finito.  P = 0.10 da stato locale, griglie estese a w piu' bassi; d6 = riferimento con la griglia nuova.
# Sottomettere da test/.  Log: out/report_20261103/mini_sct/SK0.10_d{6,7,8}.log
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=130 NOMG=32 NWT=31 WT_MIN=1e-9 OMG_MIN=1e-9 KMIN=1e-6 NKT=18
R=out/report_20261103/mini_sct
for d in 6 7 8; do
  DELTA=1e-$d python3 -u test/integration_audit/sct_radiale.py 0.10 max 14 "SK0.10_d$d" "$R/P0.10_max.npz" > "$R/SK0.10_d$d.log" 2>&1
done
