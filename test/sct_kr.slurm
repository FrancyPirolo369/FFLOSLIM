#!/bin/bash
#SBATCH --job-name=sct_kr
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=80G
#SBATCH --mail-user=francesco.pirolo2@unibo.it
#SBATCH --mail-type=FAIL
# Tabella di Sigma estesa in k (KR = 3 invece di 0.6): prova di Luttinger e scarto di g dalla pipeline.  P = 0.20.  Sottomettere da test/.
# Previsione se I viene dalla coda di contatto tagliata: I_up ~ -5.1e-4, I_dn ~ -5.7e-4 invece di -2.9e-3, -4.0e-3.
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG=26 NWT=25 KR=3.0 NKT=18 STOP_TOL=0.001
R=out/report_20261103/mini_sct
python3 -u test/integration_audit/sct_radiale.py 0.20 max 30 SK0.20_kr3 "$R/P0.20_max.npz" > "$R/SK0.20_kr3.log" 2>&1
NTH=1200 NW=1000 NWD=300 NTHK=160 python3 -u test/integration_audit/sct_radiale.py g 0.20 "$R/SK0.20_kr3.npz" 2>&1 | grep -a "^P " > "$R/kr3.txt"
python3 -u test/integration_audit/audit_sct.py t6b "$R/SK0.20_kr3.npz" 0.20 >> "$R/kr3.txt" 2>&1
