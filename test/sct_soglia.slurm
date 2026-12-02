#!/bin/bash
#SBATCH --job-name=sct_soglia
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
# Delta grande.  Default: pin esatto a Q_FF, esiste uno stato valido col massimo a Q_FF e fino a che delta?  Uso, da test/: sbatch ... sct_soglia.slurm 0.20
# Con --export=ALL,PIN=max,DLIST="1e-3 1e-4": pin sul massimo, cupola contro delta.  Tag SK<P>_<pin><delta>.
# Valido = cupola <= delta (nessuna riga sopracritica) e nessun W tagliato.  Righe finali in out/report_20261103/mini_sct/soglia.txt
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG=26 NWT=25 STOP_TOL=0.002
R=out/report_20261103/mini_sct
for P in "$@"; do
  START="$R/SK${P}_max.npz"
  for d in ${DLIST:-3e-3 1e-3 3e-4}; do
    T="SK${P}_${PIN:-qff}$d"
    DELTA=$d python3 -u test/integration_audit/sct_radiale.py "$P" "${PIN:-qff}" 25 "$T" "$START" > "$R/$T.log" 2>&1
    DELTA=$d NTH=1200 NW=1000 NWD=300 NTHK=160 python3 -u test/integration_audit/sct_radiale.py g "$P" "$R/$T.npz" 2>&1 | grep -a "^P " | sed "s/^/$T /" >> "$R/soglia.txt"
    START="$R/$T.npz"
  done
done
