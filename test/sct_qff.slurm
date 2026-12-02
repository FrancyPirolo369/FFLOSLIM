#!/bin/bash
#SBATCH --job-name=sct_qff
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
# Pin esatto a Q_FF nel ciclo indipendente, continuazione da SK0.20_qff.npz: la cupola resta a zero o e' un ciclo?  Sottomettere da test/.
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG=26 NWT=25
R=out/report_20261103/mini_sct
python3 -u test/integration_audit/sct_radiale.py 0.20 qff 30 SK0.20_qff "$R/SK0.20_qff.npz" >> "$R/SK0.20_qff.log" 2>&1
NTH=1200 NW=1000 NWD=300 NTHK=160 python3 -u test/integration_audit/sct_radiale.py g 0.20 "$R/SK0.20_qff.npz" 2>&1 | grep -a "^P " >> "$R/g_qff.txt"
