#!/bin/bash
# Linea critica in Matsubara con Sigma corretta: un job per P, catena automatica fino a convergenza (sct_mats.slurm).
# Uso, da test/:
#   bash launch_mats.sh                         a vuoto: dice cosa lancerebbe
#   DRY=0 bash launch_mats.sh                   lancia tutte le P che non sono gia' in coda
#   PLIST="0.75 0.20" DRY=0 bash launch_mats.sh solo quelle P
#   ALPHA=0.25 PLIST="0.55" DRY=0 bash ...      piu' smorzato
#   SUF=p PLIST="0.75 0.85" DRY=0 bash ...      seconda storia, parte dallo stato della pipeline (da_pipeline/pipe<P>_k8.npz)
#   SUF=d4 DELTA=1e-4 PLIST="0.75" DRY=0 bash ...  altro delta, parte dallo stato M<P>
#   SUF=f2 NWT=56 NKT=32 PLIST="0.75" DRY=0 bash ...  griglie dello stato piu' fitte, parte dallo stato M<P>
#   SUF=w NWT=56 NKT=32 PLIST="0.75" DRY=0 bash ...   linea con finestra WMAX 2e5 e griglie f2; partenze diverse da M<P> con cp prima
# Seguire con: bash quadro.sh      Fermare una P: scancel del job con quella P (squeue -n sct_mats -o "%.8i %.2t %.10M %o")
set -euo pipefail
cd "$(dirname "$0")"
PLIST="${PLIST:-0.75 0.20 0.40 0.65 0.85 0.10 0.30 0.50 0.60 0.70 0.80 0.90 0.95 0.05 0.15 0.25 0.35 0.45 0.55}"
mkdir -p logs
for P in $PLIST; do
  if squeue -u "$USER" -h -n sct_mats -o "%o" 2>/dev/null | grep -q "sct_mats.slurm $P${SUF:+ $SUF}\$"; then
    echo "  P $P: gia' in coda, salto"
    continue
  fi
  if [ "${DRY:-1}" = 1 ]; then
    echo "  DRY: P $P, ALPHA ${ALPHA:-0.5}"
  else
    sbatch --partition=m1,m2,m3,m4,m5,m6,m7 --job-name=sct_mats --export=ALL sct_mats.slurm "$P" ${SUF:-}
  fi
done
