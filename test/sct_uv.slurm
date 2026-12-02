#!/bin/bash
#SBATCH --job-name=sct_uv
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
# Ciclo con tagli alti larghi: k fino a kF+3, w fino a 1000, Omega fino a 3000, Q fino a 30, righe fitte a Q_FF.  P = 0.20 di default.  Sottomettere da test/.
# Serve per g assoluto e Luttinger: a tagli stretti Sigma(k,0) ad alto k non e' convergente.  Risultato in out/report_20261103/mini_sct/uv.txt
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG=36 NWT=31 WT_MAX=1000 OMG_MAX=3000 SIG_EMAX=4000 NUQMAX=4000 NU=100 NSE=90 QMAX=30 NQH=14 KR=3.0 NKT=18 QD_MIN=1e-6 NQD=40 STOP_TOL=0.001
R=out/report_20261103/mini_sct
for P in "${@:-0.20}"; do
  T="SK${P}_uv"
  python3 -u test/integration_audit/sct_radiale.py "$P" max 30 "$T" "$R/P${P}_max.npz" > "$R/$T.log" 2>&1
  { echo "== $T"; NTH=1200 NW=1000 NWD=300 NTHK=160 python3 -u test/integration_audit/sct_radiale.py g "$P" "$R/$T.npz" 2>&1 | grep -a "^P "; python3 -u test/integration_audit/audit_sct.py t6b "$R/$T.npz" "$P" 2>&1; } >> "$R/uv.txt"
done
