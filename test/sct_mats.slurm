#!/bin/bash
#SBATCH --job-name=sct_mats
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
# Una P della linea in Matsubara, stesse griglie e stessa regola di pin a ogni P (si lancia con launch_mats.sh).
# Stato M<P>: riparte da se stesso, altrimenti da SK<P>_max riportato sulle griglie nuove, altrimenti dal ciclo locale.
# Il ciclo si ferma quando D e g sono fermi; dopo 2.5 ore calcola g su griglie fini e si risottomette, finche' converge,
# oppure D supera DMAX, oppure sono passati CATENA_MAX giri.  Non tocca SK<P>_max ne' linea_SK.txt.  Risultati: M<P>.log, linea_M.txt.
# Secondo argomento "p": seconda storia M<P>p, che parte dallo stato della pipeline da_pipeline/pipe<P>_k8.npz; risultati M<P>p.log, linea_Mp.txt.
# Altro secondo argomento, es. "d4" con DELTA=1e-4: storia M<P>d4 che parte dallo stato M<P>; risultati M<P>d4.log, linea_Md4.txt.
# Dal 6 nov WMAX = 2e5: la finestra |w| < 2000 della bolla rompeva la coda di Gamma e metteva in Sigma un termine spurio +i c w. Le storie con suffisso w sono le prime con questa finestra.
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export WMAX="${WMAX:-2e5}" WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW="${NW:-140}" NOMG=32 NWT="${NWT:-28}" WT_MAX=200 OMG_MAX=600 NQL=12 NQH=14 QMAX=30 KR=8 NKT="${NKT:-16}" WIN_MIN=0
export SIG_EMAX=1e7 NUQMAX=1e7 NU=115 NSE=130 NSM=70 SIG_QUAD=simpson
export ALPHA="${ALPHA:-0.5}" STOP_TOL="${STOP_TOL:-0.0005}" STOP_G="${STOP_G:-0.0002}"
P="$1"
SUF="${2:-}"
R=out/report_20261103/mini_sct
T="M$P$SUF"
L="$R/$T.log"
CATENA="${CATENA:-0}"
FINE="NTH=1200 NW=1000 NWD=300 NTHK=160"
if [ -f "$R/$T.npz" ]; then
  START="$R/$T.npz"
elif [ "$SUF" = p ]; then
  START="$R/da_pipeline/pipe${P}_k8.npz"
elif [ -n "$SUF" ] && [ -f "$R/M$P.npz" ]; then
  START="$R/M$P.npz"
elif [ -f "$R/SK${P}_max.npz" ]; then
  START="$R/SK${P}_max.npz"
else
  [ -f "$R/P${P}_max.npz" ] || python3 -u test/integration_audit/mini_sct.py ciclo "$P" max 14 "P${P}_max" > "$R/P${P}_max.log" 2>&1
  START="$R/P${P}_max.npz"
fi
echo "== job $SLURM_JOB_ID giro $CATENA da $START" >> "$L"
timeout 9000 python3 -u test/integration_audit/sct_radiale.py "$P" max "${NIT:-400}" "$T" "$START" >> "$L" 2>&1
env $FINE python3 -u test/integration_audit/sct_radiale.py g "$P" "$R/$T.npz" 2>&1 | grep -a "^P " >> "$R/linea_M$SUF.txt"
if tail -n 40 "$L" | grep -a -q "convergenza:"; then
  echo "== job $SLURM_JOB_ID: convergenza" >> "$L"
  exit 0
fi
D=$(grep -a "uscita D" "$L" | tail -1 | awk '{print $3}')
if awk -v d="$D" -v m="${DMAX:-20}" 'BEGIN { exit !(d == "" || d != d || d + 0 > m + 0) }'; then
  echo "== job $SLURM_JOB_ID: D = $D oltre ${DMAX:-20}, catena fermata" >> "$L"
  exit 0
fi
if [ "$CATENA" -ge "${CATENA_MAX:-8}" ]; then
  echo "== job $SLURM_JOB_ID: $CATENA giri senza convergenza, catena fermata" >> "$L"
  exit 0
fi
cd "$SLURM_SUBMIT_DIR"
sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_mats --export=ALL,CATENA=$((CATENA + 1)) sct_mats.slurm "$P" $SUF
