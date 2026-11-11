#!/bin/bash
#SBATCH --job-name=sct_rad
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
# Ciclo SCT indipendente con Sigma(k, iw) completa (test/integration_audit/sct_radiale.py); sottomettere da test/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG=26 NWT=25
R=out/report_20261103/mini_sct
mkdir -p "$R"
for P in 0.20 0.10 0.40; do
  python3 -u test/integration_audit/sct_radiale.py "$P" max 12 "SK${P}_max" "$R/P${P}_max.npz" > "$R/SK${P}_max.log" 2>&1
done
python3 -u test/integration_audit/sct_radiale.py 0.20 qff 8 "SK0.20_qff" "$R/P0.20_qff.npz" > "$R/SK0.20_qff.log" 2>&1
