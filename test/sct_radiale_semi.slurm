#!/bin/bash
#SBATCH --job-name=sct_semi
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=80G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# Ciclo indipendente da linee strette (senza cupola nello stato di partenza), P = 0.20: esiste una soluzione senza cupola?
# SK0.20_f1 = larghezza MSCT, SK0.20_f01 = MSCT x 0.1.  Sottomettere da test/.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG=26 NWT=25
R=out/report_20261103/mini_sct
mkdir -p "$R"
SEME_F=0.1 python3 -u test/integration_audit/sct_radiale.py 0.20 max 16 SK0.20_f01 > "$R/SK0.20_f01.log" 2>&1
SEME_F=1 python3 -u test/integration_audit/sct_radiale.py 0.20 max 16 SK0.20_f1 > "$R/SK0.20_f1.log" 2>&1
