#!/bin/bash
#SBATCH --job-name=sct_pipe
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
# Ciclo in Matsubara che riparte dallo stato della pipeline (da schede/cubo_a_sk.py), stesse griglie di launch_alta.sh.
# Uso, da test/: sbatch --partition=m1,m2,m3,m4,m5,m6,m7 sct_da_pipeline.slurm 0.75     Riprende da solo se lo stato SKp<P> c'e' gia'.
# Non tocca gli stati SK<P>_max ne' linea_SK.txt.  Risultati in out/report_20261103/mini_sct/da_pipeline/: SKp<P>.log, g.txt.
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG=32 NWT=28 WT_MAX=200 OMG_MAX=600 SIG_EMAX=700 NUQMAX=700 NU=85 NSE=90 QMAX=15 NQH=10 KR=1.5 WIN_MIN=0 NQL=12
export ALPHA="${ALPHA:-0.25}" STOP_TOL="${STOP_TOL:-0.001}"
P="$1"
R=out/report_20261103/mini_sct
D="$R/da_pipeline"
T="SKp$P"
FINE="NTH=1200 NW=1000 NWD=300 NTHK=160"
if [ ! -f "$R/$T.npz" ]; then
  { echo "== $T: stato pipeline di partenza"; env $FINE python3 -u test/integration_audit/sct_radiale.py g "$P" "$D/pipe$P.npz" 2>&1 | grep -a "^P "; } >> "$D/g.txt"
  START="$D/pipe$P.npz"
else
  START="$R/$T.npz"
fi
python3 -u test/integration_audit/sct_radiale.py "$P" max "${NIT:-60}" "$T" "$START" >> "$D/$T.log" 2>&1
{ echo "== $T: dopo il ciclo"; env $FINE python3 -u test/integration_audit/sct_radiale.py g "$P" "$R/$T.npz" 2>&1 | grep -a "^P "; } >> "$D/g.txt"
