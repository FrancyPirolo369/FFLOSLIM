#!/bin/bash
#SBATCH --job-name=mini_k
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
# Dipendenza di Sigma da k sulla cupola (test/integration_audit/mini_k.py), dagli stati di mini_sct.slurm; sottomettere da test/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=500 NW=170 NOMG=34 NWT=33
for c in "0.20 P0.20_max" "0.10 P0.10_max" "0.05 P0.05_max" "0.30 P0.30_max" "0.40 P0.40_max"; do
  set -- $c
  python3 -u test/integration_audit/mini_k.py "$1" "$2" > "out/report_20261103/mini_sct/k_$2.log" 2>&1
done
