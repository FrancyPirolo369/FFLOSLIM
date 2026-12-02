#!/bin/bash
#SBATCH --job-name=sct_g
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# g assoluto degli stati SK*.npz del ciclo indipendente, griglie fini (ancora libera controllata: C = ln(2W)/8pi entro 1e-4).
# Scrive out/report_20261103/mini_sct/g_SK.txt.  Sottomettere da test/, anche piu' volte: rifa' tutti i file presenti.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=1200 NW=1000 NOMG=26 NWT=25 NWD=300 NTHK=160
R=out/report_20261103/mini_sct
: > "$R/g_SK.txt"
for f in "$R"/SK*.npz "$R"/P*_max.npz; do
  t=$(basename "$f" .npz); P=${t#SK}; P=${P#P}; P=${P%%_*}
  echo "== $t" >> "$R/g_SK.txt"
  python3 -u test/integration_audit/sct_radiale.py g "$P" "$f" >> "$R/g_SK.txt" 2>&1
done
