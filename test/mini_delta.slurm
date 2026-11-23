#!/bin/bash
#SBATCH --job-name=mini_delta
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=60G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# Massimo e cupola contro la distanza dalla criticita' delta, stessa ricetta e stessa eta (mini_sct.py); sottomettere da test/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=500 NW=170 NOMG=40 NWT=39 OMG_MIN=1e-9 WT_MIN=1e-9
mkdir -p out/report_20261103/mini_sct
for P in 0.20 0.10; do
  for d in 1e-2 1e-3 1e-4 1e-5 1e-6 1e-7 0; do
    DELTA="$d" python3 -u test/integration_audit/mini_sct.py ciclo "$P" max 14 "D${P}_d$d" > "out/report_20261103/mini_sct/D${P}_d$d.log" 2>&1
  done
done
