#!/bin/bash
#SBATCH --job-name=sct_poli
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
# Ciclo SCT in Matsubara con le parti di superficie di Fermi in forma chiusa (test/integration_audit/sct_poli.py, 11 nov 2026).
# Uso (da test/, con launch_poli.sh):  sbatch ... --export=ALL sct_poli.slurm P STATO_DI_PARTENZA.npz SUF
# Storia M<P><SUF>: riparte da se stessa se esiste.  Si risottomette (CATENA_MAX giri) finche' converge.
# g del ciclo = g finale: la bolla e' in forma chiusa piu' un resto convergente a 1e-7 (niente passo "g fine" come in sct_mats).
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WMAX="${WMAX:-2e5}" WORKERS="$SLURM_CPUS_PER_TASK" NW="${NW:-280}" NOMG="${NOMG:-32}" NWT="${NWT:-56}" WT_MAX="${WT_MAX:-200}" OMG_MAX="${OMG_MAX:-600}"
export NQL=12 NQH="${NQH:-14}" QMAX="${QMAX:-30}" KR="${KR:-8}" NKT="${NKT:-32}" WIN_MIN=0 NWD="${NWD:-186}" DPI_W=500 DPI_WMIN=1e-9
export SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE="${NSE:-260}" NSM="${NSM:-140}" SIG_QUAD=simpson SIG_LOG="${SIG_LOG:-1}"   # 11 nov: Sigma in ln Omega, punti x2
export ALPHA="${ALPHA:-0.5}" AA_M="${AA_M:-5}" STOP_TOL="${STOP_TOL:-0.0005}" STOP_G="${STOP_G:-0.0002}"
P="$1"; START="$2"; SUF="${3:-poli}"
R=out/report_20261103/mini_sct
T="M$P$SUF"
L="$R/$T.log"
CATENA="${CATENA:-0}"
[ -f "$R/$T.npz" ] && START="$R/$T.npz"
echo "== job $SLURM_JOB_ID giro $CATENA da $START (KR $KR NKT $NKT QMAX $QMAX NWT $NWT WT_MAX $WT_MAX OMG_MAX $OMG_MAX NOMG $NOMG)" >> "$L"
timeout 10200 python3 -u test/integration_audit/sct_poli.py "$P" max "${NIT:-400}" "$T" "$START" >> "$L" 2>&1
rc=$?
if tail -n 40 "$L" | grep -a -q "convergenza:"; then
  echo "== job $SLURM_JOB_ID: convergenza" >> "$L"; exit 0
fi
if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ]; then              # 124 = fine del tempo (si riparte), altro = errore: niente catena a vuoto
  echo "== job $SLURM_JOB_ID: errore (codice $rc), catena fermata" >> "$L"; exit 1
fi
if [ "$CATENA" -ge "${CATENA_MAX:-8}" ]; then
  echo "== job $SLURM_JOB_ID: $CATENA giri senza convergenza, catena fermata" >> "$L"; exit 0
fi
cd "$SLURM_SUBMIT_DIR"
sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_poli --export=ALL,CATENA=$((CATENA + 1)) sct_poli.slurm "$P" "$START" "$SUF"
