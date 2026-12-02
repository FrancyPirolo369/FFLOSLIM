#!/bin/bash
#SBATCH --job-name=passo_mats
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --qos=normal
#SBATCH --account=teorica
#SBATCH --constraint=matrix
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=80G
# Un solo passo grezzo del ciclo Matsubara (schede/passo_grezzo.py) da uno stato, con le griglie del ciclo e la quadratura di dPi data via env.
# Uso (da test/): sbatch --export=ALL,NW=..,NWD=..,... passo_mats.slurm P STATO.npz USCITA.npz     (si lancia con launch_passo.sh)
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WMAX="${WMAX:-2e5}" WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW="${NW:-140}" NOMG=32 NWT="${NWT:-56}" WT_MAX=200 OMG_MAX=600 NQL=12 NQH=14 QMAX=30 KR=8 NKT="${NKT:-32}" WIN_MIN=0
export SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE=130 NSM=70 SIG_QUAD=simpson
echo "== job $SLURM_JOB_ID: NW $NW NWD ${NWD:-70} NKC ${NKC:-30} NKC_DN ${NKC_DN:-0} NTHK ${NTHK:-80} DPI_W ${DPI_W:-50} DPI_WMIN ${DPI_WMIN:-1e-11}" > "${3%.npz}.log"
python3 -u test/integration_audit/schede/passo_grezzo.py "$1" "$2" "$3" >> "${3%.npz}.log" 2>&1
