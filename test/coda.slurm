#!/bin/bash
#SBATCH --job-name=coda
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
# Diagnostica della coda di n(k) sugli stati sct_poli (11 nov 2026).  Da test/:
#   sbatch --partition=m1,m2,m3,m4,m5,m6,m7 coda.slurm tan M0.75poliKL M0.85poliKL ...   contatto dalle coppie + Luttinger (tan_c.py)
#   sbatch --partition=m1,m2,m3,m4,m5,m6,m7 coda.slurm sigma M0.75poliKL                  strada Sigma -> n(k): base, anelli, NQH 60
# Griglia dei run poliKL (KR 32 ...); uscite in out/report_20261110/ (tan_c_*.txt, coda_<tag>.log)
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WORKERS="$SLURM_CPUS_PER_TASK"
export WMAX=2e5 NW=280 NWD=186 DPI_W=500 DPI_WMIN=1e-9 WIN_MIN=0 NQL=12 QMAX=60 KR=32 NKT=44 WT_MAX=2000 NWT=70 OMG_MAX=600 NOMG=32
export SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE=260 NSM=140 SIG_QUAD=simpson SIG_LOG=1 POLI_PASSO_O=1 POLI_NQR_ALTE=24
R=out/report_20261103/mini_sct
O=out/report_20261110
mkdir -p "$O"
modo="$1"; shift
case "$modo" in
  tan)
    python3 -u test/integration_audit/tan_c.py "$@" ;;
  sigma)
    T="$1"; P="${T:1:4}"; L="$O/coda_$T.log"
    echo "== job $SLURM_JOB_ID: $T base" > "$L"
    P=$P STATO=$R/$T.npz NQH=20 TAB=$O/tabs_$T.npz OUT=$O/cs_${T}_base.npz python3 -u test/integration_audit/coda_sigma.py >> "$L" 2>&1
    echo "== anelli (maglia Q fitta a |Q-k| = kF partner)" >> "$L"
    P=$P STATO=$R/$T.npz NQH=20 KS="6 10 16" FINE_Q=1 TAB=$O/tabs_$T.npz OUT=$O/cs_${T}_anelli.npz python3 -u test/integration_audit/coda_sigma.py >> "$L" 2>&1
    echo "== NQH 60 (righe della bolla a Q grande x3)" >> "$L"
    P=$P STATO=$R/$T.npz NQH=60 TAB=$O/tabs_${T}_nqh60.npz OUT=$O/cs_${T}_nqh60.npz python3 -u test/integration_audit/coda_sigma.py >> "$L" 2>&1 ;;
  *) echo "modo sconosciuto: $modo (tan | sigma)"; exit 1 ;;
esac
