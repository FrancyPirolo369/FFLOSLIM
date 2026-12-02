#!/bin/bash
#SBATCH --job-name=sct_linea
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
# Linea critica dal ciclo indipendente in Matsubara.  Uso, da test/: sbatch --partition=... sct_linea.slurm 0.30 0.50 0.05
# Per ogni P: ciclo locale se manca, ciclo con Sigma(k) fino a convergenza (riprende se lo stato SK esiste), poi g su griglie fini.  Una riga per P in out/report_20261103/mini_sct/linea_SK.txt
cd "$SLURM_SUBMIT_DIR/.."
module load python/3.14.3
source ~/venvs/fflo-sc/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="test/integration_audit:${PYTHONPATH:-}"
export STOP_TOL="${STOP_TOL:-0.003}" WORKERS="$SLURM_CPUS_PER_TASK" NTH=300 NW=110 NOMG="${NOMG:-26}" NWT="${NWT:-25}"
R=out/report_20261103/mini_sct
mkdir -p "$R"
for P in "$@"; do
  if [ -n "${FRESH:-}" ]; then                                 # griglie nuove: non si riparte dallo stato vecchio
    for e in npz log; do [ -f "$R/SK${P}_max.$e" ] && mv "$R/SK${P}_max.$e" "$R/SK${P}_max.$e.vecchio"; done
    [ -n "${FRESH_LOCALE:-}" ] && rm -f "$R/P${P}_max.npz"
  fi
  [ -f "$R/P${P}_max.npz" ] || python3 -u test/integration_audit/mini_sct.py ciclo "$P" max 14 "P${P}_max" > "$R/P${P}_max.log" 2>&1
  START="$R/P${P}_max.npz"; [ -f "$R/SK${P}_max.npz" ] && START="$R/SK${P}_max.npz"   # riprende se lo stato SK c'e' gia'
  python3 -u test/integration_audit/sct_radiale.py "$P" max "${NIT:-40}" "SK${P}_max" "$START" >> "$R/SK${P}_max.log" 2>&1 || echo "P $P: ciclo fallito" >> "$R/linea_SK.txt"
  NTH=1200 NW=1000 NWD=300 NTHK=160 python3 -u test/integration_audit/sct_radiale.py g "$P" "$R/SK${P}_max.npz" 2>&1 | grep -a "^P " >> "$R/linea_SK.txt"
done
