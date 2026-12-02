#!/bin/bash
#SBATCH --job-name=mini_sct
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=60G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# Ciclo SCT minimo in Matsubara (test/integration_audit/mini_sct.py), sottomettere da test/.
# Parte dalla larghezza MSCT, non servono cube.  Uscita: out/report_20261103/mini_sct/P<P>_<pin>.{log,npz}
set -euo pipefail
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=500 NW=170 NOMG=34 NWT=33
mkdir -p out/report_20261103/mini_sct
for c in "0.20 max" "0.10 max" "0.05 max" "0.30 max" "0.40 max" "0.20 qff"; do
  set -- $c
  python3 -u test/integration_audit/mini_sct.py ciclo "$1" "$2" 14 "P$1_$2" > "out/report_20261103/mini_sct/P$1_$2.log" 2>&1
done
